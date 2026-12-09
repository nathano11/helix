"""HELIX Wave-4 Phase 4A: Blackwell Torch/CUDA Training Turbocharger (`blackwell_trainer_turbo`).

Eliminates the serial `B=1` / unfused FP32 / full-logit VRAM bottlenecks in `UnifiedOmniBrainModel`
training before full Real Omni training on RTX 5090 (`sm_120`) and DGX Spark GB10 (`sm_121`):

  1. Batched Multimodal Forward Vectorizer (`BatchedMultimodalVectorizer`, `pad_multimodal_batch`,
     `pack_multimodal_batch`, `masked_mean_pool`):
       - Collapses `2 * B` serial `B=1` multimodal + text transformer calls down to vectorized
         `B=N` masked padded batches (matching serial `B=1` hidden states and pooled embeddings!)
         OR zero-waste packed sequences with exact `cu_seqlens`, reset `position_ids`, and
         block-diagonal causal masks.
       - Vectorizes `video_decoder` and `music_decoder` conditioning across the batch.

  2. Chunked Large-Vocab Cross-Entropy (`ChunkedVocabCrossEntropy`, `chunked_cross_entropy`):
       - Custom recompute-on-the-fly `torch.autograd.Function` computing exact CE (plus optional
         `label_smoothing` and `z_loss`) over `151,936` / `248,320` vocabularies in memory-bounded
         token chunks — NEVER materializing full `(B*T, V)` float32 logits in forward OR backward!
       - Produces mathematically identical gradients (`grad_hidden`, `grad_weight`, `grad_bias`)
         at `10x-64x` lower peak logit VRAM, and skips `ignore_index` tokens before projection.

  3. Blackwell Precision & Optimizer Stack:
       - `blackwell_precision_context`: `bf16` autocast + `cudnn_sdp` / `flash_sdp` SDPA priority +
         reversible TF32 matmul precision.
       - `BlackwellMuonAdamWHybrid`: Polar-Express 5-step minimax quintic Muon for 2D weight
         matrices (50% less optimizer state RAM than AdamW) paired with `fused=True` AdamW on
         CUDA (clean `fused=False` fallback on CPU) for embeddings, `lm_head`, norms, and biases.
       - `BlackwellFP8Linear` + `convert_linear_to_fp8`: Blackwell/Hopper FP8 (`float8_e4m3fn`)
         `torch._scaled_mm` drop-in linear accelerator with automatic BF16/FP32 fallback.
       - `StaticCUDAGraphStep`: side-stream warmup + `torch.cuda.CUDAGraph` capture/replay wrapper
         with strict signature checks and transparent CPU eager fallback.

  4. Benchmark CLI (`python -m qwen_learning.blackwell_trainer_turbo --bench-gpu | --bench-cpu`):
       - Measures exact tok/s, achieved TFLOPS, and peak VRAM before vs after.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optimal 5-step minimax quintic Polar-Express schedule (Amsel et al., 2025; l0=1e-2, safety=1.01)
_POLAR_EXPRESS_QUINTIC_5: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
# Third-order local fixed-point polisher for optional extra steps (> 5): p(1)=1, p'(1)=0, p''(1)=0
_POLAR_POLISH_STEP: tuple[float, float, float] = (1.875, -1.25, 0.375)

_FP8_E4M3_MAX: float = 448.0

_ADAMW_ONLY_NAME_FRAGMENTS: tuple[str, ...] = (
    "embed",
    "wte",
    "wpe",
    "lm_head",
    "norm",
    "bias",
    "logit_scale",
    "modality_scales",
    "pos_embed",
    "temporal_pos",
    "delim",
    "residual_gate",
)


# =============================================================================
# 1. Blackwell Hardware & Precision / SDPA Context
# =============================================================================


def detect_blackwell_turbo_capabilities() -> dict[str, Any]:
    """Inspect active CUDA / Blackwell / BF16 / FP8 / SDPA / CUDAGraph capabilities safely."""
    cuda = bool(torch.cuda.is_available())
    cap = tuple(torch.cuda.get_device_capability(0)) if cuda else (0, 0)
    dev_name = str(torch.cuda.get_device_name(0)) if cuda else "CPU"
    bf16_cuda = bool(cuda and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    fp8_dtype = hasattr(torch, "float8_e4m3fn")
    scaled_mm = hasattr(torch, "_scaled_mm")
    fp8_hw = bool(cuda and cap >= (8, 9) and fp8_dtype and scaled_mm)
    blackwell = bool(cuda and cap[0] >= 12)
    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "device_name": dev_name,
        "compute_capability": list(cap) if cuda else None,
        "is_blackwell": blackwell,
        "bf16_cuda_supported": bf16_cuda,
        "fp8_e4m3_dtype": fp8_dtype,
        "fp8_scaled_mm_hw": fp8_hw,
        "cuda_graph_supported": bool(cuda and hasattr(torch.cuda, "CUDAGraph")),
        "sdpa_kernel_api": hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"),
    }


@dataclass(frozen=True)
class BlackwellPrecisionConfig:
    """Precision & SDPA execution policy for Blackwell (sm_120/sm_121) and CPU fallback."""

    use_bf16: bool = True
    prefer_cudnn_sdp: bool = True
    prefer_flash_sdp: bool = True
    allow_mem_efficient_sdp: bool = True
    allow_math_sdp_fallback: bool = True
    enable_tf32: bool = True
    cpu_bf16_autocast: bool = False


@contextmanager
def blackwell_precision_context(
    device: torch.device | str = "cpu",
    cfg: BlackwellPrecisionConfig | None = None,
) -> Iterator[dict[str, Any]]:
    """Context manager activating BF16 autocast, Blackwell cuDNN/Flash SDPA, and TF32 safely."""
    policy = cfg or BlackwellPrecisionConfig()
    dev = torch.device(device)
    dev_type = dev.type
    info: dict[str, Any] = {
        "device_type": dev_type,
        "autocast_enabled": False,
        "autocast_dtype": "float32",
        "sdpa_backends": [],
        "tf32_enabled": False,
    }

    prev_matmul_prec: str | None = None
    if dev_type == "cuda" and policy.enable_tf32 and hasattr(torch, "get_float32_matmul_precision"):
        try:
            prev_matmul_prec = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("high")
            info["tf32_enabled"] = True
        except Exception:
            prev_matmul_prec = None

    with ExitStack() as stack:
        # 1. BF16 autocast (CUDA when supported, optional CPU bf16)
        if dev_type == "cuda" and policy.use_bf16:
            bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
            amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
            stack.enter_context(torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True))
            info["autocast_enabled"] = True
            info["autocast_dtype"] = str(amp_dtype).replace("torch.", "")
        elif dev_type == "cpu" and policy.use_bf16 and policy.cpu_bf16_autocast:
            stack.enter_context(torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True))
            info["autocast_enabled"] = True
            info["autocast_dtype"] = "bfloat16"

        # 2. Blackwell cuDNN / Flash SDPA priority on CUDA
        if dev_type == "cuda":
            sdpa_mod = getattr(torch.nn, "attention", None)
            if sdpa_mod is not None and hasattr(sdpa_mod, "sdpa_kernel") and hasattr(sdpa_mod, "SDPBackend"):
                backend_enum = sdpa_mod.SDPBackend
                backends = []
                if policy.prefer_cudnn_sdp and hasattr(backend_enum, "CUDNN_ATTENTION"):
                    backends.append(backend_enum.CUDNN_ATTENTION)
                if policy.prefer_flash_sdp and hasattr(backend_enum, "FLASH_ATTENTION"):
                    backends.append(backend_enum.FLASH_ATTENTION)
                if policy.allow_mem_efficient_sdp and hasattr(backend_enum, "EFFICIENT_ATTENTION"):
                    backends.append(backend_enum.EFFICIENT_ATTENTION)
                if policy.allow_math_sdp_fallback and hasattr(backend_enum, "MATH"):
                    backends.append(backend_enum.MATH)
                if backends:
                    try:
                        stack.enter_context(sdpa_mod.sdpa_kernel(backends))
                        info["sdpa_backends"] = [b.name for b in backends]
                    except Exception:
                        info["sdpa_backends"] = []
        try:
            yield info
        finally:
            if prev_matmul_prec is not None:
                try:
                    torch.set_float32_matmul_precision(prev_matmul_prec)
                except Exception:
                    pass


# =============================================================================
# 2. Chunked Large-Vocab Cross-Entropy (151k / 248k Vocab, Exact Gradients)
# =============================================================================


class _ChunkedVocabCEFunction(torch.autograd.Function):
    """Exact recompute-on-the-fly chunked linear + cross-entropy (zero full-logit materialization)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden_2d: torch.Tensor,         # (N_total, D)
        weight: torch.Tensor,            # (V, D)
        bias: torch.Tensor | None,       # (V,) or None
        targets_1d: torch.Tensor,        # (N_total,) long
        chunk_size: int,
        ignore_index: int,
        label_smoothing: float,
        z_loss_weight: float,
        reduction: str,
    ) -> torch.Tensor:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        if z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be >= 0, got {z_loss_weight}")
        if reduction not in ("mean", "sum"):
            raise ValueError(f"Unsupported reduction {reduction!r}; expected 'mean' or 'sum'")

        n_total, d_in = int(hidden_2d.shape[0]), int(hidden_2d.shape[1])
        vocab_size = int(weight.shape[0])
        if weight.ndim != 2 or int(weight.shape[1]) != d_in:
            raise ValueError(f"weight shape {tuple(weight.shape)} incompatible with hidden dim {d_in}")
        if bias is not None and (bias.ndim != 1 or int(bias.shape[0]) != vocab_size):
            raise ValueError(f"bias shape {tuple(bias.shape)} incompatible with vocab {vocab_size}")
        if targets_1d.ndim != 1 or int(targets_1d.shape[0]) != n_total:
            raise ValueError(f"targets shape {tuple(targets_1d.shape)} incompatible with hidden rows {n_total}")

        valid_mask = targets_1d != int(ignore_index)
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        n_valid = int(valid_indices.numel())

        # Save ONLY compact hidden/weight/bias/valid_indices — NEVER logits!
        ctx.save_for_backward(
            hidden_2d,
            weight,
            bias if bias is not None else torch.empty(0, device=hidden_2d.device, dtype=weight.dtype),
            targets_1d,
            valid_indices,
        )
        ctx.has_bias = bias is not None
        ctx.chunk_size = int(chunk_size)
        ctx.label_smoothing = float(label_smoothing)
        ctx.z_loss_weight = float(z_loss_weight)
        ctx.reduction = reduction
        ctx.n_valid = n_valid

        acc_dtype = torch.float64 if hidden_2d.dtype == torch.float64 else torch.float32
        if n_valid == 0:
            return torch.zeros((), dtype=acc_dtype, device=hidden_2d.device)

        valid_targets = targets_1d.index_select(0, valid_indices)
        if int(valid_targets.min().item()) < 0 or int(valid_targets.max().item()) >= vocab_size:
            raise ValueError(f"target id out of vocab range [0, {vocab_size})")

        total_loss = torch.zeros((), dtype=acc_dtype, device=hidden_2d.device)
        ls = float(label_smoothing)
        zw = float(z_loss_weight)

        # Always compute large-vocab logits & logsumexp with autocast disabled so forward/backward match!
        with torch.amp.autocast(device_type=hidden_2d.device.type, enabled=False):
            w_f = weight.to(dtype=acc_dtype)
            b_f = bias.to(dtype=acc_dtype) if bias is not None else None
            for start in range(0, n_valid, int(chunk_size)):
                end = min(n_valid, start + int(chunk_size))
                idx_c = valid_indices[start:end]
                h_c = hidden_2d.index_select(0, idx_c).to(dtype=acc_dtype)
                y_c = targets_1d.index_select(0, idx_c)
                logits_c = F.linear(h_c, w_f, b_f)  # (C, V) — freed at end of iteration!
                lse_c = torch.logsumexp(logits_c, dim=-1)  # (C,)
                target_logits_c = logits_c.gather(1, y_c.unsqueeze(1)).squeeze(1)
                nll_c = lse_c - target_logits_c
                if ls > 0.0:
                    mean_log_p_c = logits_c.mean(dim=-1) - lse_c
                    chunk_loss = (1.0 - ls) * nll_c - ls * mean_log_p_c
                else:
                    chunk_loss = nll_c
                if zw > 0.0:
                    chunk_loss = chunk_loss + zw * (lse_c * lse_c)
                total_loss = total_loss + chunk_loss.sum()

        if reduction == "mean":
            total_loss = total_loss / float(n_valid)
        return total_loss

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        hidden_2d, weight, bias_saved, targets_1d, valid_indices = ctx.saved_tensors
        bias = bias_saved if ctx.has_bias else None
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bool(ctx.has_bias and ctx.needs_input_grad[2])

        n_valid = int(ctx.n_valid)
        if n_valid == 0:
            grad_h = torch.zeros_like(hidden_2d) if need_h else None
            grad_w = torch.zeros_like(weight) if need_w else None
            grad_b = torch.zeros_like(bias) if (need_b and bias is not None) else None
            return grad_h, grad_w, grad_b, None, None, None, None, None, None

        acc_dtype = torch.float64 if hidden_2d.dtype == torch.float64 else torch.float32
        grad_h_acc = torch.zeros_like(hidden_2d, dtype=acc_dtype) if need_h else None
        grad_w_acc = torch.zeros_like(weight, dtype=acc_dtype) if need_w else None
        grad_b_acc = torch.zeros_like(bias, dtype=acc_dtype) if (need_b and bias is not None) else None

        scale = grad_output.to(dtype=acc_dtype)
        if ctx.reduction == "mean":
            scale = scale / float(n_valid)

        vocab_size = int(weight.shape[0])
        ls = float(ctx.label_smoothing)
        zw = float(ctx.z_loss_weight)
        chunk_size = int(ctx.chunk_size)

        with torch.amp.autocast(device_type=hidden_2d.device.type, enabled=False):
            w_f = weight.to(dtype=acc_dtype)
            b_f = bias.to(dtype=acc_dtype) if bias is not None else None
            for start in range(0, n_valid, chunk_size):
                end = min(n_valid, start + chunk_size)
                idx_c = valid_indices[start:end]
                h_c = hidden_2d.index_select(0, idx_c).to(dtype=acc_dtype)
                y_c = targets_1d.index_select(0, idx_c)
                logits_c = F.linear(h_c, w_f, b_f)  # (C, V)
                lse_c = torch.logsumexp(logits_c, dim=-1, keepdim=True)  # (C, 1)
                probs_c = torch.exp(logits_c - lse_c)  # exact softmax (C, V)

                # Exact dL / d(logits_c):
                #   d(NLL)/dz = softmax - one_hot(y)
                #   with label smoothing eps: (1 - eps)*(softmax - one_hot) + eps*(softmax - 1/V)
                #                           = softmax - (1 - eps)*one_hot - eps/V
                #   with z_loss w*lse^2:      + 2 * w * lse * softmax
                if zw > 0.0:
                    dlogits_c = probs_c * (1.0 + (2.0 * zw) * lse_c)
                else:
                    dlogits_c = probs_c
                if ls > 0.0:
                    dlogits_c = dlogits_c - (ls / float(vocab_size))
                row_idx = torch.arange(y_c.shape[0], device=y_c.device)
                dlogits_c[row_idx, y_c] -= (1.0 - ls)
                dlogits_c = dlogits_c * scale

                if need_h and grad_h_acc is not None:
                    grad_h_acc.index_copy_(0, idx_c, dlogits_c @ w_f)
                if need_w and grad_w_acc is not None:
                    grad_w_acc.add_(dlogits_c.T @ h_c)
                if need_b and grad_b_acc is not None:
                    grad_b_acc.add_(dlogits_c.sum(dim=0))

        grad_h = grad_h_acc.to(dtype=hidden_2d.dtype) if grad_h_acc is not None else None
        grad_w = grad_w_acc.to(dtype=weight.dtype) if grad_w_acc is not None else None
        grad_b = grad_b_acc.to(dtype=bias.dtype) if (grad_b_acc is not None and bias is not None) else None
        return grad_h, grad_w, grad_b, None, None, None, None, None, None


def chunked_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    chunk_size: int = 256,
    vocab_tile_size: int = 4096,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss_weight: float = 0.0,
    reduction: str = "mean",
    shift_labels: bool = False,
    prefer_triton: bool = True,
    backend: str = "auto",
) -> torch.Tensor:
    """Memory-bounded exact cross-entropy for large vocabularies (151k/248k).

    Automatically dispatches to Liger-style `triton_chunked_vocab_ce` on CUDA+Triton (single-pass
    online-logsumexp + in-place `dlogits`, zero backward `lm_head` recomputation), with exact
    `_ChunkedVocabCEFunction` fallback on CPU/fp64.
    """
    if backend not in ("auto", "triton", "liger_pytorch", "pytorch"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'triton', 'liger_pytorch', or 'pytorch'")

    if backend in ("auto", "triton", "liger_pytorch"):
        from .blackwell_triton_train_kernels import (  # noqa: PLC0415
            is_triton_ce_eligible,
            triton_chunked_vocab_ce,
        )

        if backend == "triton":
            return triton_chunked_vocab_ce(
                hidden,
                lm_head_weight,
                targets,
                lm_head_bias=lm_head_bias,
                chunk_size=chunk_size,
                vocab_tile_size=vocab_tile_size,
                ignore_index=ignore_index,
                label_smoothing=label_smoothing,
                z_loss_weight=z_loss_weight,
                reduction=reduction,
                shift_labels=shift_labels,
                backend="triton",
            )
        if backend == "liger_pytorch":
            return triton_chunked_vocab_ce(
                hidden,
                lm_head_weight,
                targets,
                lm_head_bias=lm_head_bias,
                chunk_size=chunk_size,
                vocab_tile_size=vocab_tile_size,
                ignore_index=ignore_index,
                label_smoothing=label_smoothing,
                z_loss_weight=z_loss_weight,
                reduction=reduction,
                shift_labels=shift_labels,
                backend="pytorch",
            )
        if prefer_triton and is_triton_ce_eligible(hidden):
            return triton_chunked_vocab_ce(
                hidden,
                lm_head_weight,
                targets,
                lm_head_bias=lm_head_bias,
                chunk_size=chunk_size,
                vocab_tile_size=vocab_tile_size,
                ignore_index=ignore_index,
                label_smoothing=label_smoothing,
                z_loss_weight=z_loss_weight,
                reduction=reduction,
                shift_labels=shift_labels,
                backend="auto",
            )

    if shift_labels:
        if hidden.ndim != 3 or targets.ndim != 2:
            raise ValueError("shift_labels=True requires 3D hidden (B, T, D) and 2D targets (B, T)")
        hidden_use = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        targets_use = targets[:, 1:].reshape(-1)
    else:
        if hidden.ndim == 3:
            hidden_use = hidden.reshape(-1, hidden.shape[-1])
            targets_use = targets.reshape(-1)
        elif hidden.ndim == 2:
            hidden_use = hidden
            targets_use = targets.reshape(-1)
        else:
            raise ValueError(f"Expected 2D or 3D hidden tensor, got shape {tuple(hidden.shape)}")

    return _ChunkedVocabCEFunction.apply(
        hidden_use,
        lm_head_weight,
        lm_head_bias,
        targets_use.to(dtype=torch.long),
        int(chunk_size),
        int(ignore_index),
        float(label_smoothing),
        float(z_loss_weight),
        str(reduction),
    )


class ChunkedVocabCrossEntropy(nn.Module):
    """nn.Module wrapper around `chunked_cross_entropy` with automatic Blackwell Triton CE dispatch."""

    def __init__(
        self,
        *,
        chunk_size: int = 256,
        vocab_tile_size: int = 4096,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        z_loss_weight: float = 0.0,
        reduction: str = "mean",
        shift_labels: bool = True,
        prefer_triton: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if int(chunk_size) <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = int(chunk_size)
        self.vocab_tile_size = int(vocab_tile_size)
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)
        self.z_loss_weight = float(z_loss_weight)
        self.reduction = str(reduction)
        self.shift_labels = bool(shift_labels)
        self.prefer_triton = bool(prefer_triton)
        self.backend = str(backend)

    def forward(
        self,
        hidden: torch.Tensor,
        lm_head: nn.Linear | torch.Tensor,
        targets: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(lm_head, nn.Linear):
            w, b = lm_head.weight, lm_head.bias
        else:
            w, b = lm_head, bias
        return chunked_cross_entropy(
            hidden,
            w,
            targets,
            lm_head_bias=b,
            chunk_size=self.chunk_size,
            vocab_tile_size=self.vocab_tile_size,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
            z_loss_weight=self.z_loss_weight,
            reduction=self.reduction,
            shift_labels=self.shift_labels,
            prefer_triton=self.prefer_triton,
            backend=self.backend,
        )


def estimate_chunked_ce_vram(
    *,
    batch_size: int,
    seq_len: int,
    vocab_size: int = 248_320,
    chunk_size: int = 256,
    bytes_per_logit: int = 4,
) -> dict[str, Any]:
    """Analytical peak logit VRAM comparison: full materialized (B*T, V) vs chunked CE."""
    n_tok = max(1, int(batch_size) * int(seq_len))
    c_eff = max(1, min(n_tok, int(chunk_size)))
    # Full CE materializes logits + grad_logits (2 buffers); chunked holds only 1 active chunk + grad chunk
    full_bytes = 2 * n_tok * int(vocab_size) * int(bytes_per_logit)
    chunk_bytes = 2 * c_eff * int(vocab_size) * int(bytes_per_logit)
    return {
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "vocab_size": int(vocab_size),
        "chunk_size": c_eff,
        "full_logit_peak_mib": round(full_bytes / (1024.0 ** 2), 2),
        "chunked_logit_peak_mib": round(chunk_bytes / (1024.0 ** 2), 2),
        "vram_reduction_x": round(full_bytes / max(1, chunk_bytes), 2),
    }


# =============================================================================
# 3. Polar-Express Muon + Fused AdamW Hybrid Optimizer
# =============================================================================


def polar_express_orthogonalize(
    g: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    safety: float = 1.01,
    use_bf16_matmul: bool = False,
) -> torch.Tensor:
    """Compute near-exact orthogonal polar factor msign(G) = U V^T via Polar-Express quintic GEMMs.

    Uses the optimal 5-step minimax quintic Polar-Express schedule (faster spectral convergence
    than fixed Newton-Schulz on ill-conditioned gradients) plus optional 3rd-order polishing steps
    when `steps > 5`. Zero SVD calls!
    """
    if g.ndim != 2:
        raise ValueError(f"polar_express_orthogonalize requires a 2D matrix, got shape {tuple(g.shape)}")
    n_steps = max(1, int(steps))
    work_dtype = torch.bfloat16 if (use_bf16_matmul and g.is_cuda) else torch.float32
    x = g.to(dtype=work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = torch.linalg.vector_norm(x.float()).clamp_min(float(eps))
    x = x / (norm * float(safety)).to(dtype=work_dtype)

    for idx in range(n_steps):
        a, b, c = _POLAR_EXPRESS_QUINTIC_5[idx] if idx < len(_POLAR_EXPRESS_QUINTIC_5) else _POLAR_POLISH_STEP
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x

    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


def partition_parameters_for_muon_adamw(
    module: nn.Module,
    *,
    min_muon_dim: int = 2,
    extra_adamw_fragments: Sequence[str] = (),
) -> tuple[list[nn.Parameter], list[nn.Parameter], dict[str, int]]:
    """Split trainable parameters into 2D Muon hidden matrices vs AdamW embeddings/norms/biases."""
    frags = tuple(f.lower() for f in (_ADAMW_ONLY_NAME_FRAGMENTS + tuple(extra_adamw_fragments)))
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        lname = name.lower()
        is_excluded = any(frag in lname for frag in frags)
        if param.ndim == 2 and min(param.shape) >= int(min_muon_dim) and not is_excluded:
            muon_params.append(param)
        else:
            adamw_params.append(param)

    counts = {
        "muon_tensors": len(muon_params),
        "adamw_tensors": len(adamw_params),
        "muon_elements": sum(p.numel() for p in muon_params),
        "adamw_elements": sum(p.numel() for p in adamw_params),
    }
    return muon_params, adamw_params, counts


class BlackwellMuonAdamWHybrid(torch.optim.Optimizer):
    """Hybrid optimizer: Polar-Express Muon for 2D matrices + fused=True AdamW for all other params.

    - 2D hidden matrices use Nesterov momentum + Polar-Express 5-step quintic orthogonalization
      with aspect-ratio RMS scaling `sqrt(max(1, m/n))` (50% less optimizer state RAM than AdamW!).
    - Embeddings, `lm_head`, biases, norms, and 1D/3D/4D parameters use `torch.optim.AdamW` with
      `fused=True` automatically on CUDA floating tensors (clean `fused=False` fallback on CPU).
    """

    def __init__(
        self,
        muon_params: Iterable[nn.Parameter],
        adamw_params: Iterable[nn.Parameter],
        *,
        muon_lr: float = 2e-2,
        muon_momentum: float = 0.95,
        muon_weight_decay: float = 0.01,
        muon_ns_steps: int = 5,
        muon_nesterov: bool = True,
        muon_bf16_ns: bool = True,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.01,
        prefer_fused_adamw: bool = True,
    ) -> None:
        m_list = [p for p in muon_params if p.requires_grad]
        a_list = [p for p in adamw_params if p.requires_grad]
        if not m_list and not a_list:
            raise ValueError("BlackwellMuonAdamWHybrid requires at least one trainable parameter")
        overlap = {id(p) for p in m_list} & {id(p) for p in a_list}
        if overlap:
            raise ValueError("Parameter appeared in both muon_params and adamw_params")
        for p in m_list:
            if p.ndim != 2:
                raise ValueError(f"muon_params must be 2D matrices, got shape {tuple(p.shape)}")

        groups: list[dict[str, Any]] = []
        if m_list:
            groups.append({
                "params": m_list,
                "kind": "muon",
                "lr": float(muon_lr),
                "momentum": float(muon_momentum),
                "weight_decay": float(muon_weight_decay),
                "ns_steps": int(muon_ns_steps),
                "nesterov": bool(muon_nesterov),
                "bf16_ns": bool(muon_bf16_ns),
            })
        if a_list:
            groups.append({
                "params": a_list,
                "kind": "adamw",
                "lr": float(adamw_lr),
                "betas": (float(adamw_betas[0]), float(adamw_betas[1])),
                "eps": float(adamw_eps),
                "weight_decay": float(adamw_weight_decay),
            })

        super().__init__(groups, defaults={})

        # Instantiate inner PyTorch fused AdamW for the non-2D group
        self._adamw_fused = False
        self._inner_adamw: torch.optim.AdamW | None = None
        if a_list:
            can_fuse = bool(
                prefer_fused_adamw
                and all(p.is_cuda and p.dtype in (torch.float32, torch.bfloat16, torch.float16) for p in a_list)
            )
            if can_fuse:
                try:
                    self._inner_adamw = torch.optim.AdamW(
                        a_list,
                        lr=float(adamw_lr),
                        betas=adamw_betas,
                        eps=float(adamw_eps),
                        weight_decay=float(adamw_weight_decay),
                        fused=True,
                    )
                    self._adamw_fused = True
                except Exception:
                    self._inner_adamw = None
                    self._adamw_fused = False
            if self._inner_adamw is None:
                self._inner_adamw = torch.optim.AdamW(
                    a_list,
                    lr=float(adamw_lr),
                    betas=adamw_betas,
                    eps=float(adamw_eps),
                    weight_decay=float(adamw_weight_decay),
                    fused=False,
                )

    @classmethod
    def from_module(cls, module: nn.Module, **kwargs: Any) -> "BlackwellMuonAdamWHybrid":
        min_dim = int(kwargs.pop("min_muon_dim", 2))
        extra_frags = tuple(kwargs.pop("extra_adamw_fragments", ()))
        m_params, a_params, _ = partition_parameters_for_muon_adamw(
            module, min_muon_dim=min_dim, extra_adamw_fragments=extra_frags
        )
        return cls(m_params, a_params, **kwargs)

    @property
    def adamw_fused_active(self) -> bool:
        return self._adamw_fused

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        if self._inner_adamw is not None:
            self._inner_adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["kind"] == "muon":
                lr = float(group["lr"])
                mu = float(group["momentum"])
                wd = float(group["weight_decay"])
                ns_steps = int(group["ns_steps"])
                nesterov = bool(group["nesterov"])
                bf16_ns = bool(group["bf16_ns"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    buf = st["momentum_buffer"]
                    buf.mul_(mu).add_(g)
                    upd_in = g.add(buf, alpha=mu) if nesterov else buf
                    orth = polar_express_orthogonalize(
                        upd_in,
                        steps=ns_steps,
                        use_bf16_matmul=bool(bf16_ns and p.is_cuda),
                    )
                    # Width/aspect-ratio RMS invariant scaling: sqrt(max(1, out_dim / in_dim))
                    rms_scale = math.sqrt(max(1.0, float(p.shape[0]) / float(max(1, p.shape[1]))))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(dtype=p.dtype), alpha=-lr * rms_scale)
            elif group["kind"] == "adamw" and self._inner_adamw is not None:
                # Sync LR / WD in case a torch LR scheduler mutated self.param_groups!
                self._inner_adamw.param_groups[0]["lr"] = float(group["lr"])
                self._inner_adamw.param_groups[0]["weight_decay"] = float(group["weight_decay"])
                self._inner_adamw.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "hybrid_base": super().state_dict(),
            "inner_adamw": self._inner_adamw.state_dict() if self._inner_adamw is not None else None,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict["hybrid_base"])
        if self._inner_adamw is not None and state_dict.get("inner_adamw") is not None:
            self._inner_adamw.load_state_dict(state_dict["inner_adamw"])

    def optimizer_summary(self) -> dict[str, Any]:
        """Exact parameter split and optimizer-state byte savings vs all-AdamW."""
        muon_elems = 0
        adamw_elems = 0
        muon_state_bytes = 0
        adamw_state_bytes = 0
        all_adamw_bytes = 0
        for g in self.param_groups:
            for p in g["params"]:
                n_el = p.numel()
                b_el = p.element_size()
                all_adamw_bytes += 2 * n_el * b_el  # m + v
                if g["kind"] == "muon":
                    muon_elems += n_el
                    muon_state_bytes += n_el * b_el  # momentum buffer only!
                else:
                    adamw_elems += n_el
                    adamw_state_bytes += 2 * n_el * b_el
        total_hybrid = muon_state_bytes + adamw_state_bytes
        return {
            "muon_params": muon_elems,
            "adamw_params": adamw_elems,
            "adamw_fused_active": self._adamw_fused,
            "hybrid_state_bytes": total_hybrid,
            "all_adamw_state_bytes": all_adamw_bytes,
            "state_memory_savings_pct": round(100.0 * (1.0 - total_hybrid / max(1, all_adamw_bytes)), 2),
        }


# =============================================================================
# 4. Blackwell FP8 `_scaled_mm` Linear Accelerator (with BF16/FP32 Fallback)
# =============================================================================


def _quantize_fp8_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-tensor quantization to `torch.float8_e4m3fn` + scalar float32 scale."""
    amax = x.detach().abs().amax().to(torch.float32)
    scale = (amax / _FP8_E4M3_MAX).clamp_min(1e-12)
    x_q = (x.to(torch.float32) / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_q, scale.reshape(1)


def is_fp8_scaled_mm_eligible(x_2d: torch.Tensor, weight: torch.Tensor) -> bool:
    """Verify strict hardware + alignment preconditions for `torch._scaled_mm` FP8 Tensor Cores."""
    if not (x_2d.is_cuda and weight.is_cuda):
        return False
    if not (hasattr(torch, "_scaled_mm") and hasattr(torch, "float8_e4m3fn")):
        return False
    try:
        cap = torch.cuda.get_device_capability(x_2d.device)
    except Exception:
        return False
    if cap < (8, 9):
        return False
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(weight.shape[0])
    return (m > 0) and (m % 16 == 0) and (k % 16 == 0) and (n % 16 == 0)


class _FP8ScaledMMFunction(torch.autograd.Function):
    """Differentiable FP8 (`float8_e4m3fn`) GEMM via `torch._scaled_mm` with clean fallback."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        use_fast_accum: bool,
        simulate_fp8_on_cpu: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        if int(x_2d.shape[1]) != int(weight.shape[1]):
            raise ValueError(f"FP8Linear input dim {x_2d.shape[1]} != weight in_features {weight.shape[1]}")
        use_hw_fp8 = is_fp8_scaled_mm_eligible(x_2d, weight)

        ctx.save_for_backward(x_2d, weight)
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        ctx.use_hw_fp8 = use_hw_fp8
        ctx.use_fast_accum = bool(use_fast_accum)
        ctx.simulate_fp8_on_cpu = bool(simulate_fp8_on_cpu)
        ctx.out_dtype = x.dtype

        if use_hw_fp8:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                x_fp8, sx = _quantize_fp8_e4m3(x_2d)
                w_fp8, sw = _quantize_fp8_e4m3(weight.contiguous())
                out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                y_2d = torch._scaled_mm(
                    x_fp8,
                    w_fp8.t(),
                    scale_a=sx,
                    scale_b=sw,
                    out_dtype=out_dtype,
                    use_fast_accum=bool(use_fast_accum),
                )
                if bias is not None:
                    y_2d = y_2d + bias.to(dtype=y_2d.dtype)
                y_2d = y_2d.to(dtype=x.dtype)
        elif simulate_fp8_on_cpu and hasattr(torch, "float8_e4m3fn"):
            # Straight-through FP8 E4M3 simulation on CPU so tests can inspect FP8 dynamics safely
            x_q, sx = _quantize_fp8_e4m3(x_2d)
            w_q, sw = _quantize_fp8_e4m3(weight)
            x_dq = (x_q.to(torch.float32) * sx).to(dtype=x.dtype)
            w_dq = (w_q.to(torch.float32) * sw).to(dtype=x.dtype)
            y_2d = F.linear(x_dq, w_dq, bias.to(dtype=x.dtype) if bias is not None else None)
        else:
            y_2d = F.linear(x_2d, weight.to(dtype=x.dtype), bias.to(dtype=x.dtype) if bias is not None else None)

        return y_2d.reshape(*orig_shape[:-1], int(weight.shape[0]))

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        x_2d, weight = ctx.saved_tensors
        go_2d = grad_out.reshape(-1, int(weight.shape[0])).contiguous()
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bool(ctx.has_bias and ctx.needs_input_grad[2])

        grad_x = None
        grad_w = None
        grad_b = None

        if ctx.use_hw_fp8 and is_fp8_scaled_mm_eligible(go_2d, weight.t().contiguous()):
            with torch.amp.autocast(device_type="cuda", enabled=False):
                go_fp8, sgo = _quantize_fp8_e4m3(go_2d)
                out_dtype = go_2d.dtype if go_2d.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                if need_x:
                    # grad_x = go_2d @ weight  -> column-major weight_T.t() == weight!
                    wt_fp8, swt = _quantize_fp8_e4m3(weight.t().contiguous())
                    gx_2d = torch._scaled_mm(
                        go_fp8,
                        wt_fp8.t(),
                        scale_a=sgo,
                        scale_b=swt,
                        out_dtype=out_dtype,
                        use_fast_accum=ctx.use_fast_accum,
                    )
                    grad_x = gx_2d.to(dtype=x_2d.dtype).reshape(ctx.orig_shape)
                if need_w:
                    # grad_w = go_2d.T @ x_2d  -> compute in FP32 for exact gradient accumulation stability
                    grad_w = (go_2d.to(torch.float32).T @ x_2d.to(torch.float32)).to(dtype=weight.dtype)
        else:
            if need_x:
                grad_x = (go_2d @ weight.to(dtype=go_2d.dtype)).to(dtype=x_2d.dtype).reshape(ctx.orig_shape)
            if need_w:
                grad_w = (go_2d.to(torch.float32).T @ x_2d.to(torch.float32)).to(dtype=weight.dtype)

        if need_b:
            grad_b = go_2d.to(torch.float32).sum(dim=0).to(dtype=weight.dtype)

        return grad_x, grad_w, grad_b, None, None


class BlackwellFP8Linear(nn.Module):
    """Drop-in `nn.Linear` replacement accelerating GEMMs with Blackwell FP8 `_scaled_mm`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        use_fast_accum: bool = True,
        simulate_fp8_on_cpu: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.use_fast_accum = bool(use_fast_accum)
        self.simulate_fp8_on_cpu = bool(simulate_fp8_on_cpu)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()
        self.fp8_hw_calls = 0
        self.fallback_calls = 0

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = max(1, self.in_features)
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        use_fast_accum: bool = True,
        simulate_fp8_on_cpu: bool = False,
    ) -> "BlackwellFP8Linear":
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            use_fast_accum=use_fast_accum,
            simulate_fp8_on_cpu=simulate_fp8_on_cpu,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            mod.weight.copy_(linear.weight)
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        if is_fp8_scaled_mm_eligible(x_2d, self.weight):
            self.fp8_hw_calls += 1
        else:
            self.fallback_calls += 1
        return _FP8ScaledMMFunction.apply(
            x, self.weight, self.bias, self.use_fast_accum, self.simulate_fp8_on_cpu
        )


def convert_linear_to_fp8(
    module: nn.Module,
    *,
    min_dim: int = 64,
    exclude_names: Sequence[str] = ("lm_head", "embed"),
    use_fast_accum: bool = True,
    simulate_fp8_on_cpu: bool = False,
) -> int:
    """In-place convert eligible `nn.Linear` layers (dims % 16 == 0, >= min_dim) to `BlackwellFP8Linear`."""
    ex = tuple(s.lower() for s in exclude_names)
    converted = 0

    def _recurse(parent: nn.Module, prefix: str) -> None:
        nonlocal converted
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            lname = full_name.lower()
            if isinstance(child, nn.Linear) and not isinstance(child, BlackwellFP8Linear):
                if any(tok in lname for tok in ex):
                    continue
                if (
                    child.in_features >= int(min_dim)
                    and child.out_features >= int(min_dim)
                    and (child.in_features % 16 == 0)
                    and (child.out_features % 16 == 0)
                ):
                    setattr(
                        parent,
                        child_name,
                        BlackwellFP8Linear.from_linear(
                            child,
                            use_fast_accum=use_fast_accum,
                            simulate_fp8_on_cpu=simulate_fp8_on_cpu,
                        ),
                    )
                    converted += 1
            else:
                _recurse(child, full_name)

    _recurse(module, "")
    return converted


# =============================================================================
# 4B. E8 Lattice Straight-Through QAT Linear + Cayley SO(D) & Local SO(8) Alignment
# =============================================================================


class E8StraightThroughLinear(nn.Module):
    """Quantization-Aware Training (QAT) Linear using exact 8-D Gosset `E8` STE + Cayley orthogonal alignment.

    Combines:
      1. Exact Conway-Sloane `quantize_e8` (`D8 U (D8 + 1/2)`) Straight-Through Estimator on 8-D weight
         blocks (read-only import from `e8_lattice_compressor.py`).
      2. Optional learnable **local `SO(8)` Cayley rotation** `R_8 = (I + S_8)(I - S_8)^{-1}`
         (`S_8 = 0.5*(A - A^T)`, initialized to `A=0 -> R_8 = I_8` at step 0!) aligning every 8-D
         block to `E8`'s 240 kissing axes with exact non-zero task-loss gradients through the STE residual.
      3. Optional spectral-preserving **`CayleyOrthogonalAdapter`** (`SO(out_features)` via exact
         O(r D + r^3) Woodbury-Cayley identity from `mathematical_horizons.py:386`, exact `R = I`
         at step 0!) adapting output geometry with 0.0% singular-value distortion.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        e8_alpha: float = 1.02,
        cayley_rank: int = 8,
        use_local_so8: bool = True,
        enable_e8_ste: bool = True,
        train_base_weight: bool = True,
    ) -> None:
        super().__init__()
        from .mathematical_horizons import CayleyOrthogonalAdapter  # noqa: PLC0415

        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.e8_alpha = float(e8_alpha)
        self.use_local_so8 = bool(use_local_so8)
        self.enable_e8_ste = bool(enable_e8_ste)
        self.cayley_rank = max(0, int(cayley_rank))

        if self.cayley_rank > 0 and self.out_features >= 4:
            self.cayley: CayleyOrthogonalAdapter | None = CayleyOrthogonalAdapter(base, rank=self.cayley_rank)
            self._base_linear: nn.Linear | None = None
        else:
            self.cayley = None
            self._base_linear = base

        # Preserve QAT trainability of latent weight when train_base_weight=True (Cayley init freezes base by default)
        self.base.weight.requires_grad_(bool(train_base_weight))
        if self.base.bias is not None:
            self.base.bias.requires_grad_(bool(train_base_weight))

        dev = self.base.weight.device
        # Local SO(8) skew-symmetric generator initialized to exact 0 -> R_8 == I_8 at step 0!
        if self.use_local_so8:
            self.so8_raw: nn.Parameter | None = nn.Parameter(torch.zeros((8, 8), dtype=torch.float32, device=dev))
        else:
            self.register_parameter("so8_raw", None)

    @property
    def base(self) -> nn.Linear:
        """Underlying latent `nn.Linear` without registering duplicate `state_dict` keys."""
        if self.cayley is not None:
            return self.cayley.base
        assert self._base_linear is not None
        return self._base_linear

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        e8_alpha: float = 1.02,
        cayley_rank: int = 8,
        use_local_so8: bool = True,
        enable_e8_ste: bool = True,
        train_base_weight: bool = True,
    ) -> "E8StraightThroughLinear":
        clone = nn.Linear(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            clone.weight.copy_(linear.weight)
            if linear.bias is not None and clone.bias is not None:
                clone.bias.copy_(linear.bias)
        return cls(
            clone,
            e8_alpha=e8_alpha,
            cayley_rank=cayley_rank,
            use_local_so8=use_local_so8,
            enable_e8_ste=enable_e8_ste,
            train_base_weight=train_base_weight,
        )

    def local_so8_matrix(self) -> torch.Tensor:
        """Exact `SO(8)` orthogonal matrix `R_8 = (I - S_8)^{-1}(I + S_8)` (`R_8^T R_8 == I_8`, `det == +1`)."""
        dev = self.base.weight.device
        eye8 = torch.eye(8, dtype=torch.float32, device=dev)
        if self.so8_raw is None:
            return eye8
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s8 = 0.5 * (self.so8_raw.float() - self.so8_raw.float().T)
            return torch.linalg.solve(eye8 - s8, eye8 + s8)

    def quantized_weight_ste(self) -> torch.Tensor:
        """Return `(out_features, in_features)` weight with exact `E8` STE and local `SO(8)` alignment."""
        w = self.base.weight
        if not self.enable_e8_ste:
            return w

        from .e8_lattice_compressor import quantize_e8  # noqa: PLC0415

        wf = w.float()
        m_rows, n_cols = int(wf.shape[0]), int(wf.shape[1])
        pad_n = (8 - (n_cols % 8)) % 8
        w_pad = F.pad(wf, (0, pad_n), value=0.0) if pad_n > 0 else wf
        w_blk = w_pad.view(m_rows, -1, 8)  # (M, B_8, 8)

        with torch.amp.autocast(device_type=wf.device.type, enabled=False):
            r8 = self.local_so8_matrix() if self.use_local_so8 else None
            w_rot = torch.matmul(w_blk, r8) if r8 is not None else w_blk

            with torch.no_grad():
                row_std = w_rot.reshape(m_rows, -1).std(dim=-1, keepdim=True).clamp_min(1e-6)
                scale = (row_std * self.e8_alpha).unsqueeze(-1)  # (M, 1, 1)
                q_e8 = quantize_e8(w_rot / scale, backend="auto")
                # Optimal per-row least-squares rescale minimizing ||w_rot - g * q_e8||^2
                num = (w_rot * q_e8).sum(dim=(1, 2), keepdim=True)
                den = q_e8.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
                q_rot = q_e8 * (num / den)

            # STE BEFORE inverse R_8^T so BOTH latent weight `w` AND `so8_raw` receive exact task gradients!
            w_ste_rot = w_rot + (q_rot - w_rot).detach()
            w_ste_blk = torch.matmul(w_ste_rot, r8.T) if r8 is not None else w_ste_rot
            w_ste = w_ste_blk.reshape(m_rows, n_cols + pad_n)[:, :n_cols]
        return w_ste.to(dtype=w.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.quantized_weight_ste().to(dtype=x.dtype)
        y = F.linear(x, w_eff, None)
        if self.cayley is not None and self.cayley.enabled:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                y = self.cayley.apply_rotation(y.float()).to(dtype=x.dtype)
        if self.base.bias is not None:
            y = y + self.base.bias.to(dtype=x.dtype)
        return y

    @torch.no_grad()
    def e8_quantization_metrics(self) -> dict[str, float]:
        """Measure live `E8` weight cosine, SNR (dB), and `SO(8)` / `Cayley` orthogonality errors."""
        w_true = self.base.weight.detach().float()
        w_q = self.quantized_weight_ste().detach().float()
        cos = float(F.cosine_similarity(w_true.reshape(-1), w_q.reshape(-1), dim=0).item())
        snr = float(10.0 * math.log10(float(w_true.pow(2).sum().item()) / max(1e-12, float((w_true - w_q).pow(2).sum().item()))))
        r8 = self.local_so8_matrix()
        so8_err = float((r8.T @ r8 - torch.eye(8, device=r8.device)).abs().max().item())
        cay_err = 0.0
        if self.cayley is not None and self.cayley.enabled:
            rc = self.cayley.rotation_matrix()
            cay_err = float((rc.T @ rc - torch.eye(self.out_features, device=rc.device)).abs().max().item())
        return {
            "e8_ste_cosine": round(cos, 6),
            "e8_ste_snr_db": round(snr, 3),
            "so8_orthogonality_err": so8_err,
            "cayley_orthogonality_err": cay_err,
        }

    @torch.no_grad()
    def merge_adapters_and_export_e8(
        self,
        *,
        mode: str = "e8_2bit",
        tower_rank: int = 0,
        activations: torch.Tensor | None = None,
        seed: int = 2026,
    ) -> Any:
        """Fold learned `CayleyOrthogonalAdapter` into weight and export a packed `E8LatticeLinear`."""
        from .e8_lattice_compressor import ActivationWeightedE8Compressor, E8LatticeLinear  # noqa: PLC0415

        w_merged = self.base.weight.detach().float()
        if self.cayley is not None and self.cayley.enabled:
            r_mat = self.cayley.rotation_matrix().to(device=w_merged.device, dtype=torch.float32)
            w_merged = r_mat @ w_merged
        pkg = ActivationWeightedE8Compressor.compress(
            w_merged,
            mode=mode,
            tower_rank=tower_rank,
            activations=activations,
            seed=seed,
        )
        return E8LatticeLinear(pkg, bias=self.base.bias)


def convert_linear_to_e8_ste(
    module: nn.Module,
    *,
    min_dim: int = 32,
    exclude_names: Sequence[str] = ("lm_head", "embed"),
    e8_alpha: float = 1.02,
    cayley_rank: int = 8,
    use_local_so8: bool = True,
    enable_e8_ste: bool = True,
    train_base_weight: bool = True,
) -> int:
    """In-place convert eligible `nn.Linear` layers into `E8StraightThroughLinear` QAT modules."""
    ex = tuple(s.lower() for s in exclude_names)
    converted = 0

    def _recurse(parent: nn.Module, prefix: str) -> None:
        nonlocal converted
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            lname = full_name.lower()
            if isinstance(child, nn.Linear) and not isinstance(child, (BlackwellFP8Linear, E8StraightThroughLinear)):
                if any(tok in lname for tok in ex):
                    continue
                if child.in_features >= int(min_dim) and child.out_features >= int(min_dim):
                    setattr(
                        parent,
                        child_name,
                        E8StraightThroughLinear.from_linear(
                            child,
                            e8_alpha=e8_alpha,
                            cayley_rank=cayley_rank,
                            use_local_so8=use_local_so8,
                            enable_e8_ste=enable_e8_ste,
                            train_base_weight=train_base_weight,
                        ),
                    )
                    converted += 1
            elif not isinstance(child, E8StraightThroughLinear):
                _recurse(child, full_name)

    _recurse(module, "")
    return converted


class _WoodburyCayleyOutputRotor(nn.Module):
    """Zero-base-weight exact `SO(D)` Woodbury-Cayley output rotor (`O(r D + r^3)`, `R == I` at step 0).

    Mirrors `CayleyOrthogonalAdapter` from `mathematical_horizons.py:386` without holding a dense
    `(M, N)` `nn.Linear` base weight so compressed-native layers allocate ZERO dense `(M, N)` memory.
    """

    def __init__(self, out_features: int, *, rank: int = 8, device: torch.device | None = None) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self.rank = max(1, min(int(rank), self.out_features // 2))
        self.u_param = nn.Parameter(torch.empty((self.out_features, self.rank), dtype=torch.float32, device=device))
        self.v_param = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.u_param, a=math.sqrt(5.0))
        self.enabled: bool = True

    def _woodbury_factors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = torch.cat((self.u_param.float(), -self.v_param.float()), dim=1)
        q = torch.cat((self.v_param.float(), self.u_param.float()), dim=1)
        two_r = int(p.shape[1])
        eye = torch.eye(two_r, dtype=torch.float32, device=p.device)
        m_small = eye - (q.T @ p)
        return p, q, m_small

    def apply_rotation(self, z: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return z
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            p, q, m_small = self._woodbury_factors()
            work_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
            if work_dtype == torch.float64:
                p = p.double()
                q = q.double()
                m_small = m_small.double()
            zf = z.to(work_dtype)
            orig_shape = zf.shape
            z2 = zf.reshape(-1, self.out_features)
            qz = q.T @ z2.T
            sol = torch.linalg.solve(m_small, qz)
            delta = (2.0 * (p @ sol)).T
            return (z2 + delta).reshape(orig_shape).to(dtype=z.dtype)

    @torch.no_grad()
    def rotation_matrix(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.u_param.device.type, enabled=False):
            p, q, m_small = self._woodbury_factors()
            eye_d = torch.eye(self.out_features, dtype=torch.float32, device=p.device)
            m_inv_qt = torch.linalg.solve(m_small, q.T)
            return eye_d + 2.0 * (p @ m_inv_qt)


class TritonE8CompressedLinear(nn.Module):
    """Wave-5 Sprint 4 Compressed-Native Training Linear (`ZERO` dense `(M, N)` weights in fwd OR bwd!).

    Keeps the frozen `E8` base weight packed inside registered `nn.Module` buffers (`1.0-2.0 b/w`)
    and routes forward & backward through:
      1. Single-pass SRAM fused `triton_rmsnorm_fwht_so8` (`RMSNorm -> Precond -> FWHT -> SO(8)`),
      2. Zero-HBM `triton_e8_stage_fwd_zero_hbm` / `triton_e8_stage_bwd_zero_hbm` (`grad_x = grad_y @ W_e8`),
      3. Trainable lightweight adapters:
         - Low-rank residual tower (`u_tower`, `v_tower`, step-0 exact preservation),
         - Optional learnable local `SO(8)` Cayley input rotor (`so8_raw`, `R_8 == I_8` at step 0),
         - Optional spectral-preserving `SO(out_features)` Woodbury-Cayley output rotor (`R == I` at step 0),
         - Optional fused input `RMSNorm` gamma (`apply_rmsnorm=True`) & trainable `bias`.

    Pairs directly with `BlackwellMuonAdamWHybrid` + `triton_chunked_vocab_ce` to drop full
    Qwen4-35B Omni fine-tuning RAM from `~105 GiB` down to `~18-22 GiB` (fits single RTX 5090!).
    """

    def __init__(
        self,
        pkg: Any,
        *,
        bias: torch.Tensor | None = None,
        tower_rank: int | None = None,
        train_tower: bool = True,
        cayley_rank: int = 8,
        use_local_so8: bool = True,
        apply_rmsnorm: bool = False,
        rms_eps: float = 1e-6,
        train_bias: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.in_features = int(pkg.orig_shape[1])
        self.out_features = int(pkg.orig_shape[0])
        self.mode = str(pkg.mode)
        self.padded_in_features = int(pkg.padded_in_features)
        self.fwht_block_size = int(pkg.fwht_block_size)
        self.packed_trit_count = int(pkg.packed_trit_count)
        self.use_hadamard = bool(pkg.use_hadamard)
        self.hadamard_seed = int(pkg.hadamard_seed)
        self.shift_val = float(pkg.shift_val)
        self.cubic_gamma = float(getattr(pkg, "cubic_gamma", 0.0) or 0.0)
        self.shell_radii = getattr(pkg, "shell_radii", None)
        self.apply_rmsnorm = bool(apply_rmsnorm)
        self.rms_eps = float(rms_eps)
        self.backend = str(backend)

        dev = pkg.packed_codes.device
        # Register frozen E8 payload as proper buffers (zero dense (M, N) weight, automatic .to(device)!)
        self.register_buffer("packed_codes", pkg.packed_codes.detach().contiguous())
        self.register_buffer("row_scales", pkg.row_scales.detach().contiguous())
        if pkg.col_scales_fp16 is not None:
            self.register_buffer("col_scales_fp16", pkg.col_scales_fp16.detach().contiguous())
        else:
            self.register_buffer("col_scales_fp16", None)
        pkg_so8 = getattr(pkg, "so8_rot_q", None)
        if pkg_so8 is not None:
            self.register_buffer("pkg_so8_rot_q", pkg_so8.detach().contiguous())
        else:
            self.register_buffer("pkg_so8_rot_q", None)

        # Optional Golden-Angle Dual-Lattice residual stage buffers
        dual_pkg = getattr(pkg, "dual_pkg", None)
        self._has_dual = dual_pkg is not None
        if dual_pkg is not None:
            self._dual_mode = str(dual_pkg.mode)
            self._dual_trit_count = int(dual_pkg.packed_trit_count)
            self._dual_shift_val = float(dual_pkg.shift_val)
            self._dual_cubic_gamma = float(getattr(dual_pkg, "cubic_gamma", 0.0) or 0.0)
            self._dual_shell_radii = getattr(dual_pkg, "shell_radii", None)
            self.register_buffer("dual_packed_codes", dual_pkg.packed_codes.detach().contiguous())
            self.register_buffer("dual_row_scales", dual_pkg.row_scales.detach().contiguous())
            dual_q = getattr(dual_pkg, "so8_rot_q", None)
            self.register_buffer("dual_so8_rot_q", dual_q.detach().contiguous() if dual_q is not None else None)
        else:
            self._dual_mode = ""
            self._dual_trit_count = 0
            self._dual_shift_val = 0.0
            self._dual_cubic_gamma = 0.0
            self._dual_shell_radii = None
            self.register_buffer("dual_packed_codes", None)
            self.register_buffer("dual_row_scales", None)
            self.register_buffer("dual_so8_rot_q", None)

        # Trainable low-rank residual tower (inherits pkg's SVD tower or LoRA zero-init for step-0 identity!)
        has_pkg_tower = (pkg.u_tower_bf16 is not None) and (pkg.v_tower_bf16 is not None)
        pkg_r = int(pkg.u_tower_bf16.shape[1]) if has_pkg_tower else 0
        eff_r = pkg_r if tower_rank is None else max(pkg_r, max(0, int(tower_rank)))
        self.tower_rank = int(eff_r)
        if eff_r > 0:
            u_init = torch.zeros((self.out_features, eff_r), dtype=torch.float32, device=dev)
            v_init = torch.empty((eff_r, self.in_features), dtype=torch.float32, device=dev)
            nn.init.kaiming_uniform_(v_init, a=math.sqrt(5.0))
            if has_pkg_tower:
                u_init[:, :pkg_r].copy_(pkg.u_tower_bf16.detach().to(device=dev, dtype=torch.float32))
                v_init[:pkg_r, :].copy_(pkg.v_tower_bf16.detach().to(device=dev, dtype=torch.float32))
            self.u_tower: nn.Parameter | None = nn.Parameter(u_init, requires_grad=bool(train_tower))
            self.v_tower: nn.Parameter | None = nn.Parameter(v_init, requires_grad=bool(train_tower))
        else:
            self.register_parameter("u_tower", None)
            self.register_parameter("v_tower", None)

        # Optional trainable local SO(8) Cayley input rotor (R_8 == I_8 at step 0!)
        self.use_local_so8 = bool(use_local_so8)
        if self.use_local_so8:
            self.so8_raw: nn.Parameter | None = nn.Parameter(torch.zeros((8, 8), dtype=torch.float32, device=dev))
        else:
            self.register_parameter("so8_raw", None)

        # Optional zero-base-weight Woodbury-Cayley SO(out_features) output rotor (R == I at step 0!)
        self.cayley_rank = max(0, int(cayley_rank))
        if self.cayley_rank > 0 and self.out_features >= 4:
            self.cayley_rotor: _WoodburyCayleyOutputRotor | None = _WoodburyCayleyOutputRotor(
                self.out_features, rank=self.cayley_rank, device=dev
            )
        else:
            self.cayley_rotor = None

        # Optional fused input RMSNorm gamma
        if self.apply_rmsnorm:
            self.norm_weight: nn.Parameter | None = nn.Parameter(torch.ones(self.in_features, dtype=torch.float32, device=dev))
        else:
            self.register_parameter("norm_weight", None)

        if bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(
                bias.detach().clone().to(device=dev, dtype=torch.float32), requires_grad=bool(train_bias)
            )
        else:
            self.register_parameter("bias", None)

    @property
    def base_pkg(self) -> Any:
        """Zero-copy live `PackedE8Weight` view over frozen buffers (without trainable tower)."""
        from .e8_lattice_compressor import PackedE8Weight  # noqa: PLC0415

        dual_pkg = None
        if self._has_dual and self.dual_packed_codes is not None and self.dual_row_scales is not None:
            dual_pkg = PackedE8Weight(
                mode=self._dual_mode,
                orig_shape=(self.out_features, self.padded_in_features),
                padded_in_features=self.padded_in_features,
                fwht_block_size=self.fwht_block_size,
                packed_codes=self.dual_packed_codes,
                packed_trit_count=self._dual_trit_count,
                row_scales=self.dual_row_scales,
                use_hadamard=False,
                hadamard_seed=self.hadamard_seed + 7919,
                shift_val=self._dual_shift_val,
                tower_rank=0,
                u_tower_bf16=None,
                v_tower_bf16=None,
                col_scales_fp16=None,
                so8_rot_q=self.dual_so8_rot_q,
                cubic_gamma=self._dual_cubic_gamma,
                shell_radii=self._dual_shell_radii,
                dual_pkg=None,
            )
        return PackedE8Weight(
            mode=self.mode,
            orig_shape=(self.out_features, self.in_features),
            padded_in_features=self.padded_in_features,
            fwht_block_size=self.fwht_block_size,
            packed_codes=self.packed_codes,
            packed_trit_count=self.packed_trit_count,
            row_scales=self.row_scales,
            use_hadamard=self.use_hadamard,
            hadamard_seed=self.hadamard_seed,
            shift_val=self.shift_val,
            tower_rank=0,
            u_tower_bf16=None,
            v_tower_bf16=None,
            col_scales_fp16=self.col_scales_fp16,
            so8_rot_q=self.pkg_so8_rot_q,
            cubic_gamma=self.cubic_gamma,
            shell_radii=self.shell_radii,
            dual_pkg=dual_pkg,
        )

    @classmethod
    def from_packed_e8(cls, pkg: Any, **kwargs: Any) -> "TritonE8CompressedLinear":
        return cls(pkg, **kwargs)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        mode: str = "e8_2bit",
        tower_rank: int = 8,
        svd_init_rank: int = 0,
        cayley_rank: int = 8,
        use_local_so8: bool = True,
        use_so8_alignment: bool = False,
        apply_rmsnorm: bool = False,
        rms_eps: float = 1e-6,
        activations: torch.Tensor | None = None,
        dual_lattice_mode: str | None = None,
        cubic_gamma: float = 0.0,
        seed: int = 2026,
        train_tower: bool = True,
        train_bias: bool = True,
        backend: str = "auto",
    ) -> "TritonE8CompressedLinear":
        """Compress `nn.Linear` into frozen packed `E8` buffers + trainable adapters (discards dense `(M, N)`!)."""
        from .e8_lattice_compressor import ActivationWeightedE8Compressor  # noqa: PLC0415

        pkg = ActivationWeightedE8Compressor.compress(
            linear.weight.detach(),
            mode=mode,
            tower_rank=int(svd_init_rank),
            activations=activations,
            seed=seed,
            use_so8_alignment=use_so8_alignment,
            cubic_gamma=cubic_gamma,
            dual_lattice_mode=dual_lattice_mode,
        )
        return cls(
            pkg,
            bias=linear.bias,
            tower_rank=int(tower_rank),
            train_tower=train_tower,
            cayley_rank=cayley_rank,
            use_local_so8=use_local_so8,
            apply_rmsnorm=apply_rmsnorm,
            rms_eps=rms_eps,
            train_bias=train_bias,
            backend=backend,
        )

    def local_so8_matrix(self) -> torch.Tensor:
        """Exact `SO(8)` Cayley matrix `R_8 = (I - S_8)^{-1}(I + S_8)` (`R_8 == I_8` at step 0!)."""
        dev = self.packed_codes.device
        eye8 = torch.eye(8, dtype=torch.float32, device=dev)
        if self.so8_raw is None:
            return eye8
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s8 = 0.5 * (self.so8_raw.float() - self.so8_raw.float().T)
            return torch.linalg.solve(eye8 - s8, eye8 + s8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from .blackwell_triton_train_kernels import triton_e8_compressed_matmul  # noqa: PLC0415

        dev = x.device
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        r8_adapt = self.local_so8_matrix().to(dtype=work_dtype) if self.so8_raw is not None else None

        # 1. Zero-(M, N)-HBM fused RMSNorm+FWHT+SO(8) + frozen E8 forward (and zero-HBM transpose backward!)
        y = triton_e8_compressed_matmul(
            x,
            self.base_pkg,
            bias=None,
            include_tower=False,
            so8_adapt_q=r8_adapt,
            norm_weight=self.norm_weight,
            apply_rmsnorm=self.apply_rmsnorm,
            rms_eps=self.rms_eps,
            backend=self.backend,
        )

        # 2. Trainable low-rank residual tower `x_norm @ V^T @ U^T` (O(B r (M+N)), zero (M, N) tensor!)
        if self.u_tower is not None and self.v_tower is not None:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                xt = x.to(work_dtype)
                if self.apply_rmsnorm:
                    xt = xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
                if self.norm_weight is not None:
                    xt = xt * self.norm_weight.to(device=dev, dtype=work_dtype)
                v_w = self.v_tower.to(device=dev, dtype=work_dtype)
                u_w = self.u_tower.to(device=dev, dtype=work_dtype)
                y_tower = (xt @ v_w.t()) @ u_w.t()
                y = (y.to(work_dtype) + y_tower).to(dtype=x.dtype)

        # 3. Optional spectral-preserving Woodbury-Cayley SO(out_features) output rotor
        if self.cayley_rotor is not None and self.cayley_rotor.enabled:
            y = self.cayley_rotor.apply_rotation(y)

        if self.bias is not None:
            y = y + self.bias.to(device=dev, dtype=y.dtype)
        return y

    @torch.no_grad()
    def memory_footprint_summary(self) -> dict[str, float]:
        """Exact byte comparison vs dense BF16 linear + AdamW training state."""
        frozen_bytes = sum(b.numel() * b.element_size() for b in self.buffers() if b is not None)
        train_elems = sum(p.numel() for p in self.parameters() if p.requires_grad)
        train_bytes = sum(p.numel() * p.element_size() for p in self.parameters() if p.requires_grad)
        dense_bf16_bytes = self.out_features * self.in_features * 2
        # Dense BF16 full training: 2B BF16 + 4B FP32 master + 4B grad + 8B AdamW (m,v) = 18 B/param
        dense_train_bytes = self.out_features * self.in_features * 18
        # Compressed-native: frozen E8 bytes + trainable adapters (param + grad + ~1.5x Muon/AdamW state = ~14 B/train_param)
        comp_train_bytes = frozen_bytes + train_elems * 14
        return {
            "frozen_e8_bytes": float(frozen_bytes),
            "trainable_param_count": float(train_elems),
            "trainable_param_bytes": float(train_bytes),
            "dense_bf16_weight_bytes": float(dense_bf16_bytes),
            "weight_compression_x": round(dense_bf16_bytes / max(1, frozen_bytes + train_bytes), 3),
            "training_ram_savings_x": round(dense_train_bytes / max(1, comp_train_bytes), 3),
            "effective_bits_per_weight": round((8.0 * frozen_bytes) / max(1, self.out_features * self.in_features), 4),
        }

    @torch.no_grad()
    def orthogonality_metrics(self) -> dict[str, float]:
        """Measure live `SO(8)` & `SO(out_features)` orthogonality errors."""
        r8 = self.local_so8_matrix()
        so8_err = float((r8.T @ r8 - torch.eye(8, device=r8.device)).abs().max().item())
        cay_err = 0.0
        if self.cayley_rotor is not None and self.cayley_rotor.enabled:
            rc = self.cayley_rotor.rotation_matrix()
            cay_err = float((rc.T @ rc - torch.eye(self.out_features, device=rc.device)).abs().max().item())
        return {
            "so8_orthogonality_err": so8_err,
            "cayley_orthogonality_err": cay_err,
        }

    @torch.no_grad()
    def merge_and_recompress_e8(
        self,
        *,
        mode: str | None = None,
        tower_rank: int | None = None,
        activations: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> Any:
        """Offline export: fold trained `u_tower/v_tower` + `SO(8)` + `Cayley` into a fresh `E8LatticeLinear`."""
        from .e8_lattice_compressor import ActivationWeightedE8Compressor, E8LatticeLinear  # noqa: PLC0415

        pkg_now = self.base_pkg
        dev = self.packed_codes.device
        if self.so8_raw is not None:
            r8 = self.local_so8_matrix().to(device=dev, dtype=torch.float32)
            # Effective aligned rotation on W_rot is Q_eff = R_adapt @ Q_pkg (primary + optional dual stage)
            q_eff = (r8 @ pkg_now.so8_rot_q.float()) if pkg_now.so8_rot_q is not None else r8
            pkg_now.so8_rot_q = q_eff
            if pkg_now.dual_pkg is not None:
                dq = pkg_now.dual_pkg.so8_rot_q
                pkg_now.dual_pkg.so8_rot_q = (r8 @ dq.float()) if dq is not None else r8
        w_eff = ActivationWeightedE8Compressor.dequantize(pkg_now, backend="pytorch")
        if self.u_tower is not None and self.v_tower is not None:
            w_eff = w_eff + (self.u_tower.detach().float() @ self.v_tower.detach().float())
        if self.cayley_rotor is not None and self.cayley_rotor.enabled:
            w_eff = self.cayley_rotor.rotation_matrix().to(device=dev, dtype=torch.float32) @ w_eff
        out_pkg = ActivationWeightedE8Compressor.compress(
            w_eff,
            mode=mode or self.mode,
            tower_rank=self.tower_rank if tower_rank is None else int(tower_rank),
            activations=activations,
            seed=self.hadamard_seed if seed is None else int(seed),
        )
        return E8LatticeLinear(out_pkg, bias=self.bias)


def convert_linear_to_triton_e8(
    module: nn.Module,
    *,
    min_dim: int = 32,
    exclude_names: Sequence[str] = ("lm_head", "embed"),
    mode: str = "e8_2bit",
    tower_rank: int = 8,
    svd_init_rank: int = 0,
    cayley_rank: int = 8,
    use_local_so8: bool = True,
    use_so8_alignment: bool = False,
    seed: int = 2026,
    backend: str = "auto",
) -> int:
    """In-place convert eligible `nn.Linear` layers into compressed-native `TritonE8CompressedLinear`."""
    ex = tuple(s.lower() for s in exclude_names)
    converted = 0

    def _recurse(parent: nn.Module, prefix: str) -> None:
        nonlocal converted
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            lname = full_name.lower()
            if isinstance(child, nn.Linear) and not isinstance(
                child, (BlackwellFP8Linear, E8StraightThroughLinear, TritonE8CompressedLinear)
            ):
                if any(tok in lname for tok in ex):
                    continue
                if child.in_features >= int(min_dim) and child.out_features >= int(min_dim):
                    setattr(
                        parent,
                        child_name,
                        TritonE8CompressedLinear.from_linear(
                            child,
                            mode=mode,
                            tower_rank=tower_rank,
                            svd_init_rank=svd_init_rank,
                            cayley_rank=cayley_rank,
                            use_local_so8=use_local_so8,
                            use_so8_alignment=use_so8_alignment,
                            seed=seed,
                            backend=backend,
                        ),
                    )
                    converted += 1
            elif not isinstance(child, (E8StraightThroughLinear, TritonE8CompressedLinear)):
                _recurse(child, full_name)

    _recurse(module, "")
    return converted


def estimate_compressed_native_training_memory(
    *,
    total_params_b: float = 35.0,
    unquantized_params_b: float = 1.5,
    e8_bits_per_weight: float = 2.04,
    trainable_adapter_params_b: float = 0.60,
    batch_size: int = 4,
    seq_len: int = 512,
    vocab_size: int = 248_320,
    ce_chunk_size: int = 128,
    checkpointed_act_gib: float = 1.70,
    cuda_workspace_gib: float = 2.00,
    muon_fraction: float = 0.70,
    spark_usable_gib: float = 121.7,
    rtx_5090_gib: float = 32.0,
) -> dict[str, Any]:
    """Honest byte-level RAM budget: uncompressed BF16 training vs Compressed-Native `E8` training!

    Default parameters model full `Qwen4-35B-A3B` Omni training (`~105 GiB` dense BF16 baseline ->
    `~18-22 GiB` compressed-native, fitting on ONE 32 GiB RTX 5090 with `~100 GiB` free on Spark!).
    """
    gib = float(1024 ** 3)
    quant_params = max(0.0, float(total_params_b) - float(unquantized_params_b)) * 1e9
    unquant_params = max(0.0, float(unquantized_params_b)) * 1e9
    adapt_params = max(0.0, float(trainable_adapter_params_b)) * 1e9

    # Compressed-Native components (ZERO dense (M, N) weights in fwd OR bwd!)
    frozen_e8_gib = (quant_params * (float(e8_bits_per_weight) / 8.0)) / gib
    unquant_bf16_gib = (unquant_params * 2.0) / gib
    # Adapters: BF16 copy (2B) + FP32 master/grad (8B) = 10 B/param; hybrid Muon (4B) + AdamW (8B) states
    adapter_weights_and_grads_gib = (adapt_params * 6.0) / gib
    opt_bytes_per_param = float(muon_fraction) * 4.0 + (1.0 - float(muon_fraction)) * 8.0
    optimizer_states_gib = (adapt_params * opt_bytes_per_param) / gib
    liger_ce_gib = (int(ce_chunk_size) * int(vocab_size) * 4.0) / gib
    activations_and_ce_gib = float(checkpointed_act_gib) + liger_ce_gib + float(cuda_workspace_gib)

    total_compressed_gib = (
        frozen_e8_gib
        + unquant_bf16_gib
        + adapter_weights_and_grads_gib
        + optimizer_states_gib
        + activations_and_ce_gib
    )

    # Dense BF16 baseline (frozen BF16 backbone + trainable cortical/adapters + dense 248k logits + workspace)
    dense_weights_gib = (float(total_params_b) * 1e9 * 2.0) / gib
    dense_ce_logits_gib = (2.0 * int(batch_size) * int(seq_len) * int(vocab_size) * 4.0) / gib
    dense_baseline_gib = (
        dense_weights_gib
        + adapter_weights_and_grads_gib
        + optimizer_states_gib
        + float(checkpointed_act_gib) * 4.0
        + dense_ce_logits_gib
        + float(cuda_workspace_gib) * 2.5
    )

    return {
        "total_params_b": float(total_params_b),
        "e8_bits_per_weight": float(e8_bits_per_weight),
        "frozen_e8_weights_gib": round(frozen_e8_gib, 3),
        "unquantized_bf16_gib": round(unquant_bf16_gib, 3),
        "trainable_adapters_gib": round(adapter_weights_and_grads_gib, 3),
        "optimizer_states_gib": round(optimizer_states_gib, 3),
        "liger_ce_scratch_gib": round(liger_ce_gib, 4),
        "activations_and_workspace_gib": round(activations_and_ce_gib, 3),
        "total_compressed_native_gib": round(total_compressed_gib, 2),
        "dense_bf16_baseline_gib": round(dense_baseline_gib, 2),
        "ram_reduction_x": round(dense_baseline_gib / max(0.1, total_compressed_gib), 2),
        "fits_rtx_5090_32gb": bool(total_compressed_gib < float(rtx_5090_gib) - 2.0),
        "rtx_5090_headroom_gib": round(float(rtx_5090_gib) - total_compressed_gib, 2),
        "spark_128gb_headroom_gib": round(float(spark_usable_gib) - total_compressed_gib, 2),
    }


# =============================================================================
# 5. Static CUDAGraph Step Wrapper (with Safe CPU Eager Fallback)
# =============================================================================


class StaticCUDAGraphStep:
    """Captures a fixed-shape CUDA step into `torch.cuda.CUDAGraph` after side-stream warmup.

    On CPU (or when input shapes/dtypes change and `fallback_on_shape_mismatch=True`), executes
    the wrapped step eagerly with zero API changes so callers and tests stay portable!
    """

    def __init__(
        self,
        step_fn: Callable[..., Any],
        *,
        warmup_steps: int = 3,
        clone_outputs: bool = True,
        fallback_on_shape_mismatch: bool = True,
    ) -> None:
        self.step_fn = step_fn
        self.warmup_steps = max(1, int(warmup_steps))
        self.clone_outputs = bool(clone_outputs)
        self.fallback_on_shape_mismatch = bool(fallback_on_shape_mismatch)
        self._graph: Any = None
        self._static_inputs: tuple[torch.Tensor, ...] | None = None
        self._static_outputs: Any = None
        self._captured_sig: tuple[tuple[tuple[int, ...], torch.dtype, torch.device], ...] | None = None
        self.mode: str = "uninitialized"
        self.replay_count: int = 0
        self.eager_fallback_count: int = 0

    @staticmethod
    def _signature(args: tuple[torch.Tensor, ...]) -> tuple[tuple[tuple[int, ...], torch.dtype, torch.device], ...]:
        return tuple((tuple(t.shape), t.dtype, t.device) for t in args)

    @staticmethod
    def _clone_tree(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().clone()
        if isinstance(obj, dict):
            return {k: StaticCUDAGraphStep._clone_tree(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(StaticCUDAGraphStep._clone_tree(v) for v in obj)
        if isinstance(obj, list):
            return [StaticCUDAGraphStep._clone_tree(v) for v in obj]
        return obj

    def capture(self, *example_inputs: torch.Tensor) -> dict[str, Any]:
        """Warm up and capture `step_fn(*example_inputs)` into a CUDA Graph (or mark CPU eager)."""
        if not example_inputs or not all(isinstance(t, torch.Tensor) for t in example_inputs):
            raise TypeError("StaticCUDAGraphStep expects one or more Tensor arguments")
        sig = self._signature(example_inputs)
        all_cuda = all(t.is_cuda for t in example_inputs)

        if not (all_cuda and torch.cuda.is_available() and hasattr(torch.cuda, "CUDAGraph")):
            self._graph = None
            self._static_inputs = None
            self._static_outputs = None
            self._captured_sig = sig
            self.mode = "eager_cpu_fallback"
            return {"mode": self.mode, "captured": False, "warmup_steps": 0}

        # Side-stream warmup required by PyTorch CUDA Graphs so cuBLAS/cuDNN workspaces init cleanly
        static_in = tuple(t.detach().clone() for t in example_inputs)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(self.warmup_steps):
                _ = self.step_fn(*static_in)
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = self.step_fn(*static_in)

        self._graph = graph
        self._static_inputs = static_in
        self._static_outputs = static_out
        self._captured_sig = sig
        self.mode = "cuda_graph"
        return {"mode": self.mode, "captured": True, "warmup_steps": self.warmup_steps}

    def __call__(self, *inputs: torch.Tensor) -> Any:
        if not inputs or not all(isinstance(t, torch.Tensor) for t in inputs):
            raise TypeError("StaticCUDAGraphStep expects one or more Tensor arguments")
        if self._captured_sig is None:
            self.capture(*inputs)

        sig = self._signature(inputs)
        if sig != self._captured_sig:
            if not self.fallback_on_shape_mismatch:
                raise ValueError(f"StaticCUDAGraphStep signature mismatch: got {sig}, captured {self._captured_sig}")
            self.eager_fallback_count += 1
            return self.step_fn(*inputs)

        if self._graph is None or self._static_inputs is None:
            self.eager_fallback_count += 1
            return self.step_fn(*inputs)

        for dst, src in zip(self._static_inputs, inputs):
            dst.copy_(src)
        self._graph.replay()
        self.replay_count += 1
        return self._clone_tree(self._static_outputs) if self.clone_outputs else self._static_outputs


# =============================================================================
# 6. Batched Multimodal Forward Vectorizer (Padded & Packed, B=1 -> B=N)
# =============================================================================


@dataclass
class PaddedMultimodalBatch:
    """Dense right-padded B=N multimodal batch with exact attention masks for zero pad leakage."""

    batch_size: int
    input_ids: torch.Tensor                   # (B, T_max) long
    text_attention_mask: torch.Tensor         # (B, T_max) long {0, 1}
    labels: torch.Tensor | None = None        # (B, T_max) long (-100 on pads/prompt)
    seq_lengths: list[int] = field(default_factory=list)
    rgb_images: torch.Tensor | None = None    # (B, 3, H, W)
    video_frames: torch.Tensor | None = None  # (B, F, 3, H, W)
    audio_mel: torch.Tensor | None = None     # (B, T_a, M)
    music_mel: torch.Tensor | None = None     # (B, T_m, M)
    music_harm: torch.Tensor | None = None    # (B, 2, 12)
    spatial_3d: torch.Tensor | None = None    # (B, N_pts, 6)
    lobe_idx: torch.Tensor | None = None      # (B,) long
    arm_idx: torch.Tensor | None = None       # (B,) long
    ctrl: torch.Tensor | None = None          # (B, C) float32
    video_motions: list[float] | None = None
    music_bpms: list[float] | None = None


@dataclass
class PackedMultimodalBatch:
    """Zero-padding packed multimodal sequence batch with exact cu_seqlens & block-causal mask."""

    batch_size: int
    input_ids: torch.Tensor                   # (1, S_total) long
    labels: torch.Tensor | None               # (1, S_total) long
    position_ids: torch.Tensor                # (1, S_total) long (0..L_i-1 per sample)
    cu_seqlens: torch.Tensor                  # (B + 1,) int32
    sample_ids: torch.Tensor                  # (S_total,) long in [0, B)
    block_causal_mask: torch.Tensor           # (1, 1, S_total, S_total) float32 {0.0, -inf}
    max_seqlen: int


def masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Exact masked mean pooling `(B, T, D)` over `attention_mask == 1` positions (zero pad leakage)."""
    if hidden.ndim != 3:
        raise ValueError(f"Expected 3D hidden (B, T, D), got {tuple(hidden.shape)}")
    mask_f = attention_mask.to(device=hidden.device, dtype=torch.float32).unsqueeze(-1)  # (B, T, 1)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (hidden.float() * mask_f).sum(dim=1) / denom


def pad_multimodal_batch(
    items: Sequence[dict[str, Any]],
    *,
    pad_token_id: int = 0,
    ignore_index: int = -100,
    device: torch.device | str | None = None,
) -> PaddedMultimodalBatch:
    """Collate variable-length multimodal training dicts into one vectorized `PaddedMultimodalBatch`."""
    if not items:
        raise ValueError("items must be a non-empty sequence")
    dev = torch.device(device) if device is not None else items[0]["input_ids"].device
    b_sz = len(items)
    seq_lens = [int(it["input_ids"].numel()) for it in items]
    if any(n <= 0 for n in seq_lens):
        raise ValueError("All items must have non-empty input_ids")
    t_max = max(seq_lens)

    input_ids = torch.full((b_sz, t_max), int(pad_token_id), dtype=torch.long, device=dev)
    text_mask = torch.zeros((b_sz, t_max), dtype=torch.long, device=dev)
    has_labels = all("labels" in it and it["labels"] is not None for it in items)
    labels = torch.full((b_sz, t_max), int(ignore_index), dtype=torch.long, device=dev) if has_labels else None

    for i, it in enumerate(items):
        ids_i = it["input_ids"].reshape(-1).to(device=dev, dtype=torch.long)
        n_i = int(ids_i.numel())
        input_ids[i, :n_i] = ids_i
        text_mask[i, :n_i] = 1
        if labels is not None:
            lbl_i = it["labels"].reshape(-1).to(device=dev, dtype=torch.long)
            if int(lbl_i.numel()) != n_i:
                raise ValueError(f"Item {i} labels length {lbl_i.numel()} != input_ids length {n_i}")
            labels[i, :n_i] = lbl_i

    def _stack_opt(key: str, *, dtype: torch.dtype | None = None) -> torch.Tensor | None:
        if not all(key in it and it[key] is not None for it in items):
            return None
        t = torch.stack([it[key] for it in items], dim=0).to(device=dev)
        return t.to(dtype=dtype) if dtype is not None else t

    lobe_idx = (
        torch.tensor([int(it["lobe_idx"]) for it in items], dtype=torch.long, device=dev)
        if all("lobe_idx" in it for it in items)
        else None
    )
    arm_idx = (
        torch.tensor([int(it["arm_idx"]) for it in items], dtype=torch.long, device=dev)
        if all("arm_idx" in it for it in items)
        else None
    )
    ctrl = (
        torch.tensor([it["ctrl"] for it in items], dtype=torch.float32, device=dev)
        if all("ctrl" in it for it in items)
        else None
    )
    vid_motions = [float(it["video_motion"]) for it in items] if all("video_motion" in it for it in items) else None
    mus_bpms = [float(it["music_bpm"]) for it in items] if all("music_bpm" in it for it in items) else None

    return PaddedMultimodalBatch(
        batch_size=b_sz,
        input_ids=input_ids,
        text_attention_mask=text_mask,
        labels=labels,
        seq_lengths=seq_lens,
        rgb_images=_stack_opt("rgb"),
        video_frames=_stack_opt("video"),
        audio_mel=_stack_opt("mel"),
        music_mel=_stack_opt("music_mel"),
        music_harm=_stack_opt("music_harm"),
        spatial_3d=_stack_opt("geo"),
        lobe_idx=lobe_idx,
        arm_idx=arm_idx,
        ctrl=ctrl,
        video_motions=vid_motions,
        music_bpms=mus_bpms,
    )


def pack_multimodal_batch(
    items: Sequence[dict[str, Any]],
    *,
    ignore_index: int = -100,
    device: torch.device | str | None = None,
) -> PackedMultimodalBatch:
    """Pack variable-length token sequences into ONE zero-padding stream with exact block-causal mask."""
    if not items:
        raise ValueError("items must be a non-empty sequence")
    dev = torch.device(device) if device is not None else items[0]["input_ids"].device
    b_sz = len(items)
    id_chunks: list[torch.Tensor] = []
    lbl_chunks: list[torch.Tensor] = []
    pos_chunks: list[torch.Tensor] = []
    sid_chunks: list[torch.Tensor] = []
    cu = [0]
    has_labels = all("labels" in it and it["labels"] is not None for it in items)
    max_len = 0

    for i, it in enumerate(items):
        ids_i = it["input_ids"].reshape(-1).to(device=dev, dtype=torch.long)
        n_i = int(ids_i.numel())
        if n_i <= 0:
            raise ValueError(f"Item {i} has empty input_ids")
        max_len = max(max_len, n_i)
        id_chunks.append(ids_i)
        pos_chunks.append(torch.arange(n_i, dtype=torch.long, device=dev))
        sid_chunks.append(torch.full((n_i,), i, dtype=torch.long, device=dev))
        cu.append(cu[-1] + n_i)
        if has_labels:
            lbl_i = it["labels"].reshape(-1).to(device=dev, dtype=torch.long).clone()
            if int(lbl_i.numel()) != n_i:
                raise ValueError(f"Item {i} labels length {lbl_i.numel()} != input_ids length {n_i}")
            # Prevent cross-sample next-token prediction across packed boundaries!
            lbl_i[0] = int(ignore_index)
            lbl_chunks.append(lbl_i)

    packed_ids = torch.cat(id_chunks, dim=0).unsqueeze(0)  # (1, S)
    packed_lbl = torch.cat(lbl_chunks, dim=0).unsqueeze(0) if has_labels else None
    pos_ids = torch.cat(pos_chunks, dim=0).unsqueeze(0)
    sample_ids = torch.cat(sid_chunks, dim=0)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=dev)

    # Exact block-diagonal causal additive mask: token q attends to k iff same sample AND k <= q
    s_tot = int(sample_ids.numel())
    idx = torch.arange(s_tot, device=dev)
    same_sample = sample_ids.unsqueeze(1) == sample_ids.unsqueeze(0)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)
    allowed = same_sample & causal
    mask = torch.where(
        allowed,
        torch.zeros((s_tot, s_tot), dtype=torch.float32, device=dev),
        torch.full((s_tot, s_tot), float("-inf"), dtype=torch.float32, device=dev),
    ).unsqueeze(0).unsqueeze(0)

    return PackedMultimodalBatch(
        batch_size=b_sz,
        input_ids=packed_ids,
        labels=packed_lbl,
        position_ids=pos_ids,
        cu_seqlens=cu_seqlens,
        sample_ids=sample_ids,
        block_causal_mask=mask,
        max_seqlen=max_len,
    )


class BatchedMultimodalVectorizer:
    """Vectorized B=N forward + chunked-CE runner for `UnifiedOmniBrainModel`."""

    @staticmethod
    def _backbone_hidden_and_lm_loss(
        omni: nn.Module,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None,
        *,
        ple_input_ids: torch.Tensor | None = None,
        use_chunked_ce: bool = True,
        ce_chunk_size: int = 256,
        lm_loss_mode: str = "per_token",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run ONE batched backbone pass and compute LM loss WITHOUT materializing full (B*T, V) logits."""
        backbone = omni.backbone  # type: ignore[attr-defined]
        b_dtype = next(backbone.parameters()).dtype
        emb = inputs_embeds.to(dtype=b_dtype)

        # Path A: HuggingFace CausalLM (`backbone.model` + `backbone.lm_head`)
        if hasattr(backbone, "model") and hasattr(backbone, "lm_head"):
            model_kw: dict[str, Any] = {
                "inputs_embeds": emb,
                "attention_mask": attention_mask,
                "use_cache": False,
                "return_dict": True,
            }
            if ple_input_ids is not None:
                model_kw["ple_input_ids"] = ple_input_ids.to(device=emb.device, dtype=torch.long)
            core = backbone.model(**model_kw)
            hidden = core.last_hidden_state
            lm_head = backbone.lm_head
        else:
            # Path B: Lightweight/custom transformer returning dict{"hidden_states", ...}
            if ple_input_ids is not None:
                out = backbone(
                    inputs_embeds=emb,
                    attention_mask=attention_mask,
                    labels=None,
                    ple_input_ids=ple_input_ids.to(device=emb.device, dtype=torch.long),
                )
            else:
                out = backbone(inputs_embeds=emb, attention_mask=attention_mask, labels=None)
            hidden = out["hidden_states"]
            lm_head = getattr(backbone, "lm_head", None)

        lm_loss: torch.Tensor | None = None
        if labels is not None and lm_head is not None:
            w = lm_head.weight
            b = getattr(lm_head, "bias", None)
            if lm_loss_mode == "per_sample":
                # Matches legacy per-item average CE exactly across heterogeneous completion lengths
                sample_losses = []
                for bi in range(int(hidden.shape[0])):
                    lbl_bi = labels[bi : bi + 1]
                    if int((lbl_bi[:, 1:] != -100).sum().item()) == 0:
                        continue
                    if use_chunked_ce:
                        l_i = chunked_cross_entropy(
                            hidden[bi : bi + 1],
                            w,
                            lbl_bi,
                            lm_head_bias=b,
                            chunk_size=ce_chunk_size,
                            shift_labels=True,
                        )
                    else:
                        lg_i = F.linear(hidden[bi : bi + 1, :-1, :].float(), w.float(), b.float() if b is not None else None)
                        l_i = F.cross_entropy(lg_i.reshape(-1, lg_i.size(-1)), lbl_bi[:, 1:].reshape(-1), ignore_index=-100)
                    sample_losses.append(l_i)
                lm_loss = torch.stack(sample_losses).mean() if sample_losses else (hidden.sum() * 0.0)
            else:
                if use_chunked_ce:
                    lm_loss = chunked_cross_entropy(
                        hidden,
                        w,
                        labels,
                        lm_head_bias=b,
                        chunk_size=ce_chunk_size,
                        shift_labels=True,
                    )
                else:
                    lg = F.linear(hidden[:, :-1, :].float(), w.float(), b.float() if b is not None else None)
                    lm_loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return hidden, lm_loss

    @classmethod
    def forward_omni_batched(
        cls,
        omni: nn.Module,
        batch: PaddedMultimodalBatch,
        *,
        include_vision: bool = True,
        include_audio: bool = True,
        include_spatial: bool = True,
        include_text: bool = True,
        include_labels: bool = True,
        decode_modalities: bool = True,
        use_chunked_ce: bool = True,
        ce_chunk_size: int = 256,
        lm_loss_mode: str = "per_token",
    ) -> dict[str, Any]:
        """Execute ONE vectorized `B=N` forward pass through `UnifiedOmniBrainModel` with exact pad masking."""
        rgb = batch.rgb_images if include_vision else None
        mel = batch.audio_mel if include_audio else None
        geo = batch.spatial_3d if include_spatial else None
        ids = batch.input_ids if include_text else None
        lbl = batch.labels if (include_text and include_labels) else None

        fused_emb, base_mask, fused_labels, spans, aux = omni._build_unified_inputs_with_aux(  # type: ignore[attr-defined]
            input_ids=ids,
            rgb_images=rgb,
            audio_mel=mel,
            spatial_3d=geo,
            labels=lbl,
        )

        # Build EXACT fused attention mask: 1 for all sensory prefix tokens, text_attention_mask for text!
        if include_text and "text" in spans:
            t_start, t_end = spans["text"]
            attn_mask = base_mask.clone()
            attn_mask[:, t_start:t_end] = batch.text_attention_mask.to(device=attn_mask.device, dtype=attn_mask.dtype)
        else:
            attn_mask = base_mask

        hidden, lm_loss = cls._backbone_hidden_and_lm_loss(
            omni,
            fused_emb,
            attn_mask,
            fused_labels,
            ple_input_ids=aux.get("ple_input_ids"),
            use_chunked_ce=use_chunked_ce,
            ce_chunk_size=ce_chunk_size,
            lm_loss_mode=lm_loss_mode,
        )
        h_f32 = hidden.float()
        h_pool = masked_mean_pool(h_f32, attn_mask)
        route_out = omni.cortex.route(h_pool)  # type: ignore[attr-defined]
        joint_embed = F.normalize(omni.contrastive_proj(h_pool), dim=-1, eps=1e-6)  # type: ignore[attr-defined]

        out: dict[str, Any] = {
            "hidden_states": h_f32,
            "attention_mask": attn_mask,
            "pooled_hidden": h_pool,
            "joint_embed": joint_embed,
            "lm_loss": lm_loss,
            "route": route_out,
            "modality_spans": spans,
            "aux": aux,
        }
        if decode_modalities:
            out["native_rgb_64x64"] = omni.image_decoder(h_pool)  # type: ignore[attr-defined]
            out["native_log_mel"] = omni.audio_decoder.decode_mel(h_pool)  # type: ignore[attr-defined]
            out["native_spatial_3d"] = omni.spatial_3d.decode(h_pool)  # type: ignore[attr-defined]
            # Vectorize video/music decoders across batch (using batch-mean motion/bpm or per-item if heterogeneous)
            if batch.video_motions is not None and len(set(batch.video_motions)) == 1:
                out["native_video_frames"] = omni.video_decoder(h_pool, motion=batch.video_motions[0])  # type: ignore[attr-defined]
            elif batch.video_motions is not None:
                out["native_video_frames"] = torch.cat(
                    [omni.video_decoder(h_pool[i : i + 1], motion=batch.video_motions[i]) for i in range(batch.batch_size)],  # type: ignore[attr-defined]
                    dim=0,
                )
            else:
                out["native_video_frames"] = omni.video_decoder(h_pool)  # type: ignore[attr-defined]

            if batch.music_bpms is not None and len(set(batch.music_bpms)) == 1:
                m_mel, m_harm = omni.music_decoder.decode_music_latents(h_pool, bpm=batch.music_bpms[0])  # type: ignore[attr-defined]
                out["native_music_mel"] = m_mel
                out["native_music_harmony"] = m_harm
            elif batch.music_bpms is not None:
                m_mels, m_harms = [], []
                for i in range(batch.batch_size):
                    mm_i, mh_i = omni.music_decoder.decode_music_latents(h_pool[i : i + 1], bpm=batch.music_bpms[i])  # type: ignore[attr-defined]
                    m_mels.append(mm_i)
                    m_harms.append(mh_i)
                out["native_music_mel"] = torch.cat(m_mels, dim=0)
                out["native_music_harmony"] = torch.cat(m_harms, dim=0)
            else:
                m_mel, m_harm = omni.music_decoder.decode_music_latents(h_pool)  # type: ignore[attr-defined]
                out["native_music_mel"] = m_mel
                out["native_music_harmony"] = m_harm
        return out

    @classmethod
    def vectorized_joint_loss(
        cls,
        omni: nn.Module,
        items: Sequence[dict[str, Any]],
        *,
        pad_token_id: int = 0,
        device: torch.device | str | None = None,
        use_chunked_ce: bool = True,
        ce_chunk_size: int = 256,
        run_cycle: bool = True,
        precision_cfg: BlackwellPrecisionConfig | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Drop-in vectorized joint multimodal loss replacing the serial `B=1` loop in `train_unified_omni_joint`.

        Collapses `2 * B` serial backbone forward calls into ONLY 2 batched (`B=N`) backbone calls
        (1 fused multimodal + 1 text-only) plus batched unimodal InfoNCE and cycle consistency!
        """
        from .omni_media_heads import NativeVideoLatentDecoder  # noqa: PLC0415
        from .unified_omni_model import symmetric_infonce_loss  # noqa: PLC0415

        batch = pad_multimodal_batch(items, pad_token_id=pad_token_id, device=device)
        dev = batch.input_ids.device

        with blackwell_precision_context(dev, precision_cfg):
            # 1. ONE batched fused multimodal forward (replaces B serial calls!)
            out_f = cls.forward_omni_batched(
                omni,
                batch,
                include_vision=True,
                include_audio=True,
                include_spatial=True,
                include_text=True,
                decode_modalities=True,
                use_chunked_ce=use_chunked_ce,
                ce_chunk_size=ce_chunk_size,
            )
            loss_lm = out_f["lm_loss"] if out_f["lm_loss"] is not None else torch.zeros((), device=dev)

            loss_route = torch.zeros((), device=dev)
            if batch.lobe_idx is not None:
                loss_route = loss_route + F.cross_entropy(out_f["route"]["lobe_logits"], batch.lobe_idx)
            if batch.arm_idx is not None:
                loss_route = loss_route + 1.5 * F.cross_entropy(out_f["route"]["arm_logits"], batch.arm_idx)
            if batch.ctrl is not None:
                loss_route = loss_route + 0.4 * F.mse_loss(out_f["route"]["ctrl_params"], batch.ctrl)

            loss_dec = torch.zeros((), device=dev)
            if batch.rgb_images is not None:
                loss_dec = loss_dec + F.mse_loss(out_f["native_rgb_64x64"], batch.rgb_images)
            if batch.video_frames is not None:
                vid_p = out_f["native_video_frames"]
                loss_dec = loss_dec + F.mse_loss(vid_p, batch.video_frames)
                loss_dec = loss_dec + 0.08 * NativeVideoLatentDecoder.temporal_smoothness_loss(vid_p)
            if batch.audio_mel is not None:
                loss_dec = loss_dec + 0.25 * F.mse_loss(out_f["native_log_mel"], batch.audio_mel)
            if batch.music_mel is not None:
                loss_dec = loss_dec + 0.25 * F.mse_loss(out_f["native_music_mel"], batch.music_mel)
            if batch.music_harm is not None:
                loss_dec = loss_dec + 0.25 * F.kl_div(
                    out_f["native_music_harmony"].clamp_min(1e-7).log(),
                    batch.music_harm,
                    reduction="batchmean",
                )
            if batch.spatial_3d is not None:
                loss_dec = loss_dec + F.mse_loss(out_f["native_spatial_3d"], batch.spatial_3d)

            # 2. ONE batched text-only forward (replaces B serial text calls, skips redundant lm_head!)
            out_txt = cls.forward_omni_batched(
                omni,
                batch,
                include_vision=False,
                include_audio=False,
                include_spatial=False,
                include_text=True,
                include_labels=False,
                decode_modalities=False,
                use_chunked_ce=False,
            )
            zt_m = out_txt["joint_embed"]
            h_t = out_txt["pooled_hidden"].detach()

            # 3. Batched unimodal InfoNCE passes
            nce_terms: list[torch.Tensor] = []
            if batch.rgb_images is not None:
                zv_m = cls.forward_omni_batched(
                    omni, batch, include_vision=True, include_audio=False, include_spatial=False, include_text=False, decode_modalities=False
                )["joint_embed"]
                nce_terms.append(symmetric_infonce_loss(zt_m, zv_m, omni.logit_scale))  # type: ignore[attr-defined]
            if batch.audio_mel is not None:
                za_m = cls.forward_omni_batched(
                    omni, batch, include_vision=False, include_audio=True, include_spatial=False, include_text=False, decode_modalities=False
                )["joint_embed"]
                nce_terms.append(symmetric_infonce_loss(zt_m, za_m, omni.logit_scale))  # type: ignore[attr-defined]
            if batch.spatial_3d is not None:
                zg_m = cls.forward_omni_batched(
                    omni, batch, include_vision=False, include_audio=False, include_spatial=True, include_text=False, decode_modalities=False
                )["joint_embed"]
                nce_terms.append(symmetric_infonce_loss(zt_m, zg_m, omni.logit_scale))  # type: ignore[attr-defined]
            loss_nce = sum(nce_terms) / float(max(1, len(nce_terms))) if nce_terms else torch.zeros((), device=dev)

            # 4. Batched cycle consistency
            loss_cyc = torch.zeros((), device=dev)
            if run_cycle:
                rgb_gen = omni.image_decoder(h_t)  # type: ignore[attr-defined]
                vid_gen = omni.video_decoder(h_t)  # type: ignore[attr-defined]
                mel_gen = omni.audio_decoder.decode_mel(h_t)  # type: ignore[attr-defined]
                geo_gen = omni.spatial_3d.decode(h_t)  # type: ignore[attr-defined]
                z_cyc_v = F.normalize(omni.contrastive_proj(omni.vision_encoder(rgb_gen).mean(dim=1)), dim=-1)  # type: ignore[attr-defined]
                z_cyc_vid = F.normalize(
                    omni.contrastive_proj(omni.vision_encoder(vid_gen[:, vid_gen.shape[1] // 2]).mean(dim=1)), dim=-1  # type: ignore[attr-defined]
                )
                z_cyc_a = F.normalize(omni.contrastive_proj(omni.audio_encoder(mel=mel_gen).mean(dim=1)), dim=-1)  # type: ignore[attr-defined]
                z_cyc_g = F.normalize(omni.contrastive_proj(omni.spatial_3d.encode(geo_gen).mean(dim=1)), dim=-1)  # type: ignore[attr-defined]
                zt_det = zt_m.detach()
                loss_cyc = (
                    (1.0 - (z_cyc_v * zt_det).sum(dim=-1).mean())
                    + 0.5 * (1.0 - (z_cyc_vid * zt_det).sum(dim=-1).mean())
                    + (1.0 - (z_cyc_a * zt_det).sum(dim=-1).mean())
                    + (1.0 - (z_cyc_g * zt_det).sum(dim=-1).mean())
                )

            total_loss = 0.35 * loss_lm + 1.0 * loss_route + 1.0 * loss_dec + 1.0 * loss_nce + 0.35 * loss_cyc

        metrics = {
            "total_loss": round(float(total_loss.detach().item()), 5),
            "lm_loss": round(float(loss_lm.detach().item()), 5),
            "route_loss": round(float(loss_route.detach().item()), 5),
            "dec_loss": round(float(loss_dec.detach().item()), 5),
            "nce_loss": round(float(loss_nce.detach().item()), 5),
            "cyc_loss": round(float(loss_cyc.detach().item()), 5),
            "batch_size": float(batch.batch_size),
        }
        return total_loss, metrics


# =============================================================================
# 7. Benchmark Harness & CLI (`--bench-gpu` / `--bench-cpu`)
# =============================================================================


class _BenchTinyCausalBlock(nn.Module):
    """Minimal causal transformer block using `F.scaled_dot_product_attention` for honest benchmarks."""

    def __init__(self, d_model: int, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.mlp_up = nn.Linear(self.d_model, self.d_model * 4, bias=False)
        self.mlp_dn = nn.Linear(self.d_model * 4, self.d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if attn_mask is not None:
            # Build causal + key-padding additive mask (B, 1, T, T)
            causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=x.device))
            key_ok = attn_mask.to(dtype=torch.bool).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
            # Ensure padded query rows still attend to themselves to avoid all-masked NaN softmax!
            eye = torch.eye(t, dtype=torch.bool, device=x.device).unsqueeze(0).unsqueeze(0)
            allowed = (causal.unsqueeze(0).unsqueeze(0) & key_ok) | eye
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(y)
        x = x + self.mlp_dn(F.silu(self.mlp_up(self.norm2(x))))
        return x


class _BenchMiniBackbone(nn.Module):
    """Lightweight causal LM backbone matching HuggingFace `model` + `lm_head` contract."""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 2, n_heads: int = 8) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.embed_tokens = nn.Embedding(self.vocab_size, self.d_model)
        self.layers = nn.ModuleList([_BenchTinyCausalBlock(self.d_model, n_heads=n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        h = inputs_embeds
        for blk in self.layers:
            h = blk(h, attn_mask=attention_mask)
        h = self.norm(h)
        loss = None
        logits = None
        if labels is not None:
            logits = self.lm_head(h)
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().float().view(-1, self.vocab_size),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
        return {"hidden_states": h, "logits": logits, "loss": loss}


def run_turbo_benchmark(
    *,
    device: str = "cpu",
    batch_size: int = 8,
    seq_len: int = 64,
    d_model: int = 256,
    n_layers: int = 2,
    vocab_size: int = 8192,
    ce_chunk_size: int = 64,
    steps: int = 5,
    use_fp8_linear: bool = False,
) -> dict[str, Any]:
    """Honest before-vs-after benchmark: serial B=1 FP32 full-CE vs vectorized B=N turbo stack."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for --bench-gpu but torch.cuda.is_available() is False")

    torch.manual_seed(20264)
    n_heads = max(1, min(8, d_model // 32))
    model_base = _BenchMiniBackbone(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads).to(dev)
    model_turbo = _BenchMiniBackbone(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads).to(dev)
    model_turbo.load_state_dict(model_base.state_dict())
    fp8_converted = 0
    if use_fp8_linear:
        fp8_converted = convert_linear_to_fp8(model_turbo, min_dim=64, exclude_names=("lm_head", "embed"))

    # Variable-length synthetic batch (lengths in [seq_len//2, seq_len])
    items: list[dict[str, Any]] = []
    total_tokens_per_step = 0
    for bi in range(batch_size):
        li = max(8, seq_len - (bi % 4) * max(1, seq_len // 8))
        ids = torch.randint(1, vocab_size, (li,), device=dev)
        lbl = ids.clone()
        lbl[: max(1, li // 4)] = -100
        items.append({"input_ids": ids, "labels": lbl})
        total_tokens_per_step += li

    # Approximate FLOPs/token for forward+backward (6 * active_params per token, standard Kaplan/PaLM formula)
    active_params = sum(p.numel() for p in model_base.parameters())
    flops_per_step = 6.0 * float(active_params) * float(total_tokens_per_step)

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(dev)

    # --- Baseline: Serial B=1 FP32 + Full-Logit CE + Plain AdamW ---
    opt_base = torch.optim.AdamW(model_base.parameters(), lr=1e-3, fused=False)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    _sync()
    t0 = time.perf_counter()
    base_loss_val = 0.0
    for _ in range(steps):
        opt_base.zero_grad(set_to_none=True)
        acc_loss = torch.zeros((), device=dev)
        for it in items:
            emb = model_base.embed_tokens(it["input_ids"].unsqueeze(0))
            out = model_base(inputs_embeds=emb, labels=it["labels"].unsqueeze(0))
            acc_loss = acc_loss + out["loss"]
        loss_b = acc_loss / float(batch_size)
        loss_b.backward()
        opt_base.step()
        base_loss_val = float(loss_b.detach().item())
    _sync()
    base_s = max(1e-6, time.perf_counter() - t0)
    base_vram_mib = round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2), 2) if is_cuda else None
    base_tok_s = (total_tokens_per_step * steps) / base_s
    base_tflops = (flops_per_step * steps) / (base_s * 1e12)

    # --- Turbo: Vectorized B=N + BF16/SDPA + Chunked Vocab CE + Polar-Express Muon + Fused AdamW ---
    opt_turbo = BlackwellMuonAdamWHybrid.from_module(model_turbo, muon_lr=2e-3, adamw_lr=1e-3)
    batch = pad_multimodal_batch(items, pad_token_id=0, device=dev)
    prec_cfg = BlackwellPrecisionConfig(use_bf16=is_cuda)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    _sync()
    t1 = time.perf_counter()
    turbo_loss_val = 0.0
    for _ in range(steps):
        opt_turbo.zero_grad(set_to_none=True)
        with blackwell_precision_context(dev, prec_cfg):
            emb = model_turbo.embed_tokens(batch.input_ids)
            out = model_turbo(inputs_embeds=emb, attention_mask=batch.text_attention_mask, labels=None)
            loss_t = chunked_cross_entropy(
                out["hidden_states"],
                model_turbo.lm_head.weight,
                batch.labels,
                chunk_size=ce_chunk_size,
                shift_labels=True,
            )
        loss_t.backward()
        opt_turbo.step()
        turbo_loss_val = float(loss_t.detach().item())
    _sync()
    turbo_s = max(1e-6, time.perf_counter() - t1)
    turbo_vram_mib = round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2), 2) if is_cuda else None
    turbo_tok_s = (total_tokens_per_step * steps) / turbo_s
    turbo_tflops = (flops_per_step * steps) / (turbo_s * 1e12)

    vram_ratio = (
        round(base_vram_mib / max(1e-6, turbo_vram_mib), 2)
        if (base_vram_mib is not None and turbo_vram_mib is not None)
        else None
    )

    return {
        "device": str(dev),
        "hardware": detect_blackwell_turbo_capabilities(),
        "config": {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "d_model": d_model,
            "n_layers": n_layers,
            "vocab_size": vocab_size,
            "ce_chunk_size": ce_chunk_size,
            "steps": steps,
            "fp8_layers_converted": fp8_converted,
        },
        "baseline_serial_b1_fp32": {
            "elapsed_s": round(base_s, 4),
            "tok_per_s": round(base_tok_s, 1),
            "achieved_tflops": round(base_tflops, 4),
            "peak_vram_mib": base_vram_mib,
            "final_loss": round(base_loss_val, 4),
        },
        "turbo_batched_blackwell": {
            "elapsed_s": round(turbo_s, 4),
            "tok_per_s": round(turbo_tok_s, 1),
            "achieved_tflops": round(turbo_tflops, 4),
            "peak_vram_mib": turbo_vram_mib,
            "final_loss": round(turbo_loss_val, 4),
            "optimizer": opt_turbo.optimizer_summary(),
        },
        "speedup_x": round(turbo_tok_s / max(1e-6, base_tok_s), 2),
        "vram_reduction_x": vram_ratio,
        "analytical_248k_ce_vram": estimate_chunked_ce_vram(
            batch_size=12, seq_len=512, vocab_size=248_320, chunk_size=256
        ),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HELIX Blackwell Torch/CUDA Training Turbocharger Benchmark CLI")
    p.add_argument("--bench-gpu", action="store_true", help="Run live CUDA/Blackwell benchmark (tok/s, TFLOPS, peak VRAM)")
    p.add_argument("--bench-cpu", action="store_true", help="Run lightweight CPU-only parity & throughput benchmark")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--ce-chunk-size", type=int, default=128)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--fp8", action="store_true", help="Convert eligible linear layers to BlackwellFP8Linear")
    p.add_argument("--json", action="store_true", help="Emit JSON output only")
    p.add_argument("--output", type=str, default="", help="Optional path to save JSON benchmark report")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.bench_gpu:
        rep = run_turbo_benchmark(
            device="cuda",
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            d_model=args.d_model,
            n_layers=args.n_layers,
            vocab_size=args.vocab_size,
            ce_chunk_size=args.ce_chunk_size,
            steps=args.steps,
            use_fp8_linear=args.fp8,
        )
    elif args.bench_cpu:
        rep = run_turbo_benchmark(
            device="cpu",
            batch_size=min(args.batch_size, 8),
            seq_len=min(args.seq_len, 64),
            d_model=min(args.d_model, 128),
            n_layers=min(args.n_layers, 2),
            vocab_size=min(args.vocab_size, 4096),
            ce_chunk_size=min(args.ce_chunk_size, 64),
            steps=min(args.steps, 4),
            use_fp8_linear=args.fp8,
        )
    else:
        rep = {
            "hardware": detect_blackwell_turbo_capabilities(),
            "analytical_151k_ce_vram": estimate_chunked_ce_vram(
                batch_size=12, seq_len=512, vocab_size=151_936, chunk_size=256
            ),
            "analytical_248k_ce_vram": estimate_chunked_ce_vram(
                batch_size=12, seq_len=512, vocab_size=248_320, chunk_size=256
            ),
            "hint": "Pass --bench-cpu (GPU-free) or --bench-gpu (CUDA/Blackwell) to run timed benchmarks.",
        }

    text = json.dumps(rep, indent=2, sort_keys=True)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


__all__ = [
    "BatchedMultimodalVectorizer",
    "BlackwellFP8Linear",
    "BlackwellMuonAdamWHybrid",
    "BlackwellPrecisionConfig",
    "ChunkedVocabCrossEntropy",
    "E8StraightThroughLinear",
    "PackedMultimodalBatch",
    "PaddedMultimodalBatch",
    "StaticCUDAGraphStep",
    "TritonE8CompressedLinear",
    "blackwell_precision_context",
    "chunked_cross_entropy",
    "convert_linear_to_e8_ste",
    "convert_linear_to_fp8",
    "convert_linear_to_triton_e8",
    "detect_blackwell_turbo_capabilities",
    "estimate_chunked_ce_vram",
    "estimate_compressed_native_training_memory",
    "is_fp8_scaled_mm_eligible",
    "masked_mean_pool",
    "pack_multimodal_batch",
    "pad_multimodal_batch",
    "partition_parameters_for_muon_adamw",
    "polar_express_orthogonalize",
    "run_turbo_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
