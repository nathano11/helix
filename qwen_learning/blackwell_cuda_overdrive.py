"""Wave 11B: Blackwell CUDA-Graph Overdrive, Single-Pass Fused RMSNorm+RoPE+FWHT, and torch.compile Custom Ops.

Provides three production components for Blackwell (sm_120 RTX 5090 / sm_121 DGX Spark GB10)
with mathematically exact PyTorch CPU reference fallbacks for zero-GPU CI and parity verification:

  1. `BlackwellCUDAGraphDecoder`:
     Static zero-malloc ring-buffer + CUDA-Graph 1-launch decode wrapper with exact CPU-replay
     fallback and built-in eager parity verification. Pre-allocates all static input, output,
     and KV/activation ring buffers once at capture time; every `step()` copies inputs in-place
     into fixed addresses and replays a single captured CUDA Graph (or exact CPU replay) with
     zero per-step buffer allocations.

  2. `triton_fused_rmsnorm_rope_fwht` + `@triton.jit _triton_fused_rmsnorm_rope_fwht_impl`:
     Collapses RMSNorm -> RoPE (full or partial rotary_dim) -> Rademacher signed FWHT into a
     single SRAM pass using `tl.int64` pointer arithmetic (16M+ token safe), eliminating
     intermediate activation HBM round-trips (3x-4x less activation HBM traffic) while
     maintaining `< 1e-5` fp32 parity against the exact PyTorch reference.

  3. `register_helix_blackwell_ops()`:
     Idempotently registers `helix_blackwell::fused_rmsnorm_rope_fwht`,
     `helix_blackwell::signed_fwht`, and `helix_blackwell::ring_buffer_write` via
     `torch.library.custom_op` + `register_fake` meta kernels so `torch.compile(fullgraph=True)`
     traces cleanly with zero graph breaks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

from .blackwell_kv_kernel import fwht_torch

TRITON_AVAILABLE = False
TRITON_VERSION: str | None = None
try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE = True
    TRITON_VERSION = str(getattr(triton, "__version__", "unknown"))
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


# =============================================================================
# 1. Exact PyTorch Reference + Single-Pass Triton Fused RMSNorm + RoPE + FWHT
# =============================================================================
def _validate_power_of_two(val: int, name: str) -> None:
    if val < 1 or (val & (val - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of 2, got {val}")


def _prepare_rope_cos_sin(
    cos: Optional[torch.Tensor],
    sin: Optional[torch.Tensor],
    n_rows: int,
    head_dim: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """Validate and reshape RoPE cos/sin into 2D `(n_cos_rows, half_rot)` tensors."""
    if cos is None and sin is None:
        return None, None, 0
    if cos is None or sin is None:
        raise ValueError("Both `cos` and `sin` must be provided together, or both None")
    if cos.shape != sin.shape:
        raise ValueError(f"cos shape {tuple(cos.shape)} != sin shape {tuple(sin.shape)}")
    half_rot = int(cos.shape[-1])
    rotary_dim = 2 * half_rot
    if rotary_dim > head_dim or half_rot < 1:
        raise ValueError(
            f"Invalid rotary_dim={rotary_dim} (from cos.shape[-1]={half_rot}) for head_dim={head_dim}"
        )
    if (rotary_dim & (rotary_dim - 1)) != 0:
        raise ValueError(f"rotary_dim must be a power of 2 for register-tiled RoPE, got {rotary_dim}")
    cos_2d = cos.to(device=device, dtype=dtype).reshape(-1, half_rot).contiguous()
    sin_2d = sin.to(device=device, dtype=dtype).reshape(-1, half_rot).contiguous()
    if cos_2d.shape[0] not in (1, n_rows):
        if n_rows % cos_2d.shape[0] != 0:
            raise ValueError(
                f"cos batch rows {cos_2d.shape[0]} cannot broadcast to x rows {n_rows}"
            )
    return cos_2d, sin_2d, rotary_dim


def reference_rmsnorm_rope_fwht(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
    signs: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    apply_fwht: bool = True,
) -> torch.Tensor:
    """Exact PyTorch CPU/CUDA reference for RMSNorm -> RoPE -> signed FWHT."""
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got shape {tuple(x.shape)}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    head_dim = int(x.shape[-1])
    _validate_power_of_two(head_dim, "head_dim")

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    x2d = x.reshape(-1, head_dim).to(work_dtype)
    n_rows = int(x2d.shape[0])

    # Stage 1: RMSNorm
    rms = torch.rsqrt(x2d.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    h = x2d * rms
    if weight is not None:
        if weight.ndim != 1 or int(weight.shape[0]) != head_dim:
            raise ValueError(f"weight must have shape ({head_dim},), got {tuple(weight.shape)}")
        h = h * weight.to(device=x.device, dtype=work_dtype).unsqueeze(0)

    # Stage 2: Full or Partial Rotate-Half RoPE
    if cos is not None or sin is not None:
        cos_w, sin_w, rotary_dim = _prepare_rope_cos_sin(
            cos, sin, n_rows, head_dim, x.device, dtype=work_dtype
        )
        assert cos_w is not None and sin_w is not None
        if cos_w.shape[0] == 1:
            cos_row = cos_w
            sin_row = sin_w
        elif cos_w.shape[0] == n_rows:
            cos_row = cos_w
            sin_row = sin_w
        else:
            repeat_factor = n_rows // cos_w.shape[0]
            cos_row = cos_w.repeat_interleave(repeat_factor, dim=0)
            sin_row = sin_w.repeat_interleave(repeat_factor, dim=0)

        half_r = rotary_dim // 2
        x1 = h[:, :half_r]
        x2 = h[:, half_r:rotary_dim]
        y1 = x1 * cos_row - x2 * sin_row
        y2 = x1 * sin_row + x2 * cos_row
        if rotary_dim < head_dim:
            h = torch.cat((y1, y2, h[:, rotary_dim:]), dim=-1)
        else:
            h = torch.cat((y1, y2), dim=-1)

    # Stage 3: Rademacher Signs + Normalized Orthogonal FWHT
    if signs is not None:
        if signs.ndim != 1 or int(signs.shape[0]) != head_dim:
            raise ValueError(f"signs must have shape ({head_dim},), got {tuple(signs.shape)}")
        h = h * signs.to(device=x.device, dtype=work_dtype).unsqueeze(0)

    if apply_fwht:
        h = fwht_torch(h)

    return h.reshape(orig_shape).to(dtype=orig_dtype)


def estimate_fused_hbm_traffic_bytes(
    n_rows: int,
    head_dim: int,
    rotary_dim: int = 0,
    dtype_bytes: int = 2,
    *,
    has_weight: bool = True,
    has_signs: bool = True,
) -> dict[str, Any]:
    """Compute theoretical activation HBM traffic for unfused vs 1-pass fused SRAM kernel.

    Unfused 3-kernel pipeline (RMSNorm -> RoPE -> Signed FWHT):
      - Activation reads + writes = 6 * n_rows * head_dim * dtype_bytes
    Unfused 4-kernel pipeline (RMSNorm -> RoPE -> SignFlip -> FWHT):
      - Activation reads + writes = 8 * n_rows * head_dim * dtype_bytes
    Fused 1-SRAM-pass kernel:
      - Activation reads + writes = 2 * n_rows * head_dim * dtype_bytes (read x, write out)
    """
    act_row_bytes = int(n_rows) * int(head_dim) * int(dtype_bytes)
    fused_act_bytes = 2 * act_row_bytes
    unfused_3k_act_bytes = 6 * act_row_bytes
    unfused_4k_act_bytes = 8 * act_row_bytes

    param_bytes = 0
    if has_weight:
        param_bytes += int(head_dim) * int(dtype_bytes)
    if rotary_dim > 0:
        param_bytes += int(n_rows) * int(rotary_dim) * int(dtype_bytes)
    if has_signs:
        param_bytes += int(head_dim) * int(dtype_bytes)

    return {
        "fused_activation_bytes": fused_act_bytes,
        "unfused_3kernel_activation_bytes": unfused_3k_act_bytes,
        "unfused_4kernel_activation_bytes": unfused_4k_act_bytes,
        "param_bytes": param_bytes,
        "activation_reduction_vs_3kernel": float(unfused_3k_act_bytes) / float(max(fused_act_bytes, 1)),
        "activation_reduction_vs_4kernel": float(unfused_4k_act_bytes) / float(max(fused_act_bytes, 1)),
    }


_triton_fused_rmsnorm_rope_fwht_impl: Any = None

if TRITON_AVAILABLE:

    @triton.jit
    def _triton_fused_rmsnorm_rope_fwht_impl(
        x_ptr,              # (N_ROWS, D) input activations
        w_ptr,              # (D,) RMSNorm weight (or dummy ptr if not HAS_WEIGHT)
        cos_ptr,            # (N_COS, HALF_R) float32 RoPE cos (or dummy ptr)
        sin_ptr,            # (N_COS, HALF_R) float32 RoPE sin (or dummy ptr)
        signs_ptr,          # (D,) Rademacher signs (or dummy ptr if not HAS_SIGNS)
        out_ptr,            # (N_ROWS, D) fused output
        stride_xr,          # int64 row stride of x
        stride_or,          # int64 row stride of out
        stride_cr,          # int64 row stride of cos/sin
        n_rows,             # runtime int64 total rows
        cos_repeat,         # runtime int64 repeat factor for cos rows (0 => broadcast row 0)
        eps,                # float32 RMSNorm epsilon
        HAS_WEIGHT: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HAS_SIGNS: tl.constexpr,
        APPLY_FWHT: tl.constexpr,
        D: tl.constexpr,
        LOG2_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        HALF_R: tl.constexpr,
        N_CHUNKS: tl.constexpr,
    ):
        """Single-pass SRAM-fused RMSNorm + Full/Partial RoPE + Signed Pease FWHT with tl.int64 offsets."""
        pid = tl.program_id(0).to(tl.int64)
        n_rows64 = n_rows + tl.zeros((), dtype=tl.int64)
        if pid >= n_rows64:
            return

        stride_xr64 = stride_xr + tl.zeros((), dtype=tl.int64)
        stride_or64 = stride_or + tl.zeros((), dtype=tl.int64)
        stride_cr64 = stride_cr + tl.zeros((), dtype=tl.int64)
        cos_rep64 = cos_repeat + tl.zeros((), dtype=tl.int64)

        offs_d = tl.arange(0, D).to(tl.int64)
        v = tl.load(x_ptr + pid * stride_xr64 + offs_d).to(tl.float32)

        # 1. RMSNorm in registers
        mean_sq = tl.sum(v * v, axis=0) / D
        inv_rms = tl.rsqrt(mean_sq + eps)
        v = v * inv_rms
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs_d).to(tl.float32)
            v = v * w

        # 2. Full or partial rotate-half RoPE in registers (zero HBM spill)
        if HAS_ROPE:
            cos_row = tl.where(cos_rep64 > 0, pid // tl.maximum(cos_rep64, 1), 0).to(tl.int64)
            offs_hr = tl.arange(0, HALF_R).to(tl.int64)
            c_vec = tl.load(cos_ptr + cos_row * stride_cr64 + offs_hr).to(tl.float32)
            s_vec = tl.load(sin_ptr + cos_row * stride_cr64 + offs_hr).to(tl.float32)

            if N_CHUNKS == 1:
                v2 = tl.reshape(v, (2, HALF_R))
                x1, x2 = tl.split(tl.trans(v2))
                y1 = x1 * c_vec - x2 * s_vec
                y2 = x1 * s_vec + x2 * c_vec
                v = tl.reshape(tl.trans(tl.join(y1, y2)), (D,))
            else:
                v3 = tl.reshape(v, (N_CHUNKS, 2, HALF_R))
                x1, x2 = tl.split(tl.trans(v3, (0, 2, 1)))
                chunk_ids = tl.arange(0, N_CHUNKS)[:, None]
                is_rot = chunk_ids == 0
                c_b = tl.where(is_rot, c_vec[None, :], 1.0)
                s_b = tl.where(is_rot, s_vec[None, :], 0.0)
                y1 = x1 * c_b - x2 * s_b
                y2 = x1 * s_b + x2 * c_b
                v = tl.reshape(tl.trans(tl.join(y1, y2), (0, 2, 1)), (D,))

        # 3. Rademacher signs + constant-geometry Pease FWHT in registers
        if HAS_SIGNS:
            sg = tl.load(signs_ptr + offs_d).to(tl.float32)
            v = v * sg

        if APPLY_FWHT:
            for _ in tl.static_range(0, LOG2_D):
                v2 = tl.reshape(v, (D // 2, 2))
                a, b = tl.split(v2)
                v = tl.reshape(tl.trans(tl.join(a + b, a - b)), (D,))
            v = v * INV_SQRT_D

        tl.store(out_ptr + pid * stride_or64 + offs_d, v)


def is_triton_fused_rmsnorm_rope_fwht_eligible(x: torch.Tensor) -> bool:
    """Return True when `_triton_fused_rmsnorm_rope_fwht_impl` can run on CUDA SRAM."""
    if not TRITON_AVAILABLE or not x.is_cuda or x.dtype == torch.float64:
        return False
    d = int(x.shape[-1])
    return d >= 2 and d <= 4096 and (d & (d - 1)) == 0


def triton_fused_rmsnorm_rope_fwht(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
    signs: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    apply_fwht: bool = True,
    force_reference: bool = False,
) -> torch.Tensor:
    """Fused 1-pass RMSNorm + RoPE + Signed FWHT (Triton SRAM on CUDA, exact PyTorch on CPU)."""
    if force_reference or not is_triton_fused_rmsnorm_rope_fwht_eligible(x):
        return reference_rmsnorm_rope_fwht(
            x,
            weight=weight,
            cos=cos,
            sin=sin,
            signs=signs,
            eps=eps,
            apply_fwht=apply_fwht,
        )

    orig_shape = x.shape
    head_dim = int(x.shape[-1])
    _validate_power_of_two(head_dim, "head_dim")
    x2d = x.reshape(-1, head_dim).contiguous()
    n_rows = int(x2d.shape[0])
    out2d = torch.empty_like(x2d)

    has_weight = weight is not None
    if has_weight:
        assert weight is not None
        if weight.ndim != 1 or int(weight.shape[0]) != head_dim:
            raise ValueError(f"weight must have shape ({head_dim},), got {tuple(weight.shape)}")
        w_buf = weight.contiguous()
    else:
        w_buf = x2d  # unused dummy pointer when HAS_WEIGHT=False

    has_rope = cos is not None or sin is not None
    if has_rope:
        cos_2d, sin_2d, rotary_dim = _prepare_rope_cos_sin(cos, sin, n_rows, head_dim, x.device)
        assert cos_2d is not None and sin_2d is not None
        cos_repeat = 0 if cos_2d.shape[0] == 1 else (n_rows // int(cos_2d.shape[0]))
        half_r = rotary_dim // 2
        n_chunks = head_dim // rotary_dim
        stride_cr = int(cos_2d.stride(0))
    else:
        cos_2d = x2d
        sin_2d = x2d
        rotary_dim = 2
        half_r = 1
        n_chunks = head_dim // 2
        cos_repeat = 0
        stride_cr = 1

    has_signs = signs is not None
    if has_signs:
        assert signs is not None
        if signs.ndim != 1 or int(signs.shape[0]) != head_dim:
            raise ValueError(f"signs must have shape ({head_dim},), got {tuple(signs.shape)}")
        s_buf = signs.contiguous()
    else:
        s_buf = x2d

    log2_d = int(round(math.log2(head_dim)))
    inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
    grid = (n_rows,)
    _triton_fused_rmsnorm_rope_fwht_impl[grid](
        x2d,
        w_buf,
        cos_2d,
        sin_2d,
        s_buf,
        out2d,
        int(x2d.stride(0)),
        int(out2d.stride(0)),
        stride_cr,
        n_rows,
        cos_repeat,
        float(eps),
        HAS_WEIGHT=has_weight,
        HAS_ROPE=has_rope,
        HAS_SIGNS=has_signs,
        APPLY_FWHT=bool(apply_fwht),
        D=head_dim,
        LOG2_D=log2_d,
        INV_SQRT_D=inv_sqrt_d,
        ROTARY_DIM=rotary_dim,
        HALF_R=half_r,
        N_CHUNKS=n_chunks,
    )
    return out2d.reshape(orig_shape)


# =============================================================================
# 2. BlackwellCUDAGraphDecoder: Static Zero-Malloc Ring-Buffer + 1-Launch Replay
# =============================================================================
@dataclass
class DecodeGraphStats:
    mode: str
    captured: bool
    replays: int
    ring_capacity: int
    ring_pos: int
    total_steps: int
    static_buffer_bytes: int
    launches_per_step: int


class BlackwellCUDAGraphDecoder:
    """Static zero-malloc ring-buffer + CUDA-Graph 1-launch decode wrapper with CPU-replay fallback.

    At `capture()`, allocates fixed-address static input/output/state tensors and a circular
    ring buffer of shape `(ring_capacity, *ring_slot_shape)`. On CUDA, captures `step_fn`
    into a single `torch.cuda.CUDAGraph` after warmup; on CPU (or `force_cpu_replay=True`),
    replays the exact static-buffer graph in-place so output/ring tensor `data_ptr()` never
    changes across decode steps.
    """

    def __init__(
        self,
        step_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        ring_capacity: int = 64,
        warmup_steps: int = 3,
        force_cpu_replay: bool = False,
    ) -> None:
        if int(ring_capacity) < 1:
            raise ValueError(f"ring_capacity must be >= 1, got {ring_capacity}")
        self._step_fn = step_fn
        self.ring_capacity = int(ring_capacity)
        self.warmup_steps = max(1, int(warmup_steps))
        self.force_cpu_replay = bool(force_cpu_replay)

        self._captured: bool = False
        self._mode: str = "uninitialized"
        self._graph: Any = None
        self._stream: Any = None

        self.static_input: Optional[torch.Tensor] = None
        self.static_output: Optional[torch.Tensor] = None
        self.static_ring: Optional[torch.Tensor] = None
        self.static_slot: Optional[torch.Tensor] = None
        self.static_step: Optional[torch.Tensor] = None

        self._replays: int = 0
        self._total_steps: int = 0
        self._ring_pos: int = 0

    def capture(
        self,
        sample_input: torch.Tensor,
        *,
        ring_slot_shape: Optional[tuple[int, ...]] = None,
        ring_dtype: Optional[torch.dtype] = None,
    ) -> "BlackwellCUDAGraphDecoder":
        """Allocate static zero-malloc buffers and capture CUDA Graph (or bind CPU replay)."""
        dev = sample_input.device
        dtype = sample_input.dtype
        slot_shape = tuple(ring_slot_shape) if ring_slot_shape is not None else tuple(sample_input.shape)
        r_dtype = ring_dtype if ring_dtype is not None else dtype

        self.static_input = torch.empty_like(sample_input).copy_(sample_input)
        self.static_ring = torch.zeros((self.ring_capacity, *slot_shape), device=dev, dtype=r_dtype)
        self.static_slot = torch.zeros((1,), device=dev, dtype=torch.int64)
        self.static_step = torch.zeros((1,), device=dev, dtype=torch.int64)

        use_cuda_graph = (not self.force_cpu_replay) and sample_input.is_cuda and torch.cuda.is_available()

        if use_cuda_graph:
            self._stream = torch.cuda.Stream(device=dev)
            self._stream.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(self._stream):
                for _ in range(self.warmup_steps):
                    out_warm = self._step_fn(
                        self.static_input,
                        self.static_ring,
                        self.static_slot,
                        self.static_step,
                    )
                self.static_output = torch.empty_like(out_warm)
            torch.cuda.current_stream(device=dev).wait_stream(self._stream)

            # Reset ring state cleanly before graph capture
            self.static_ring.zero_()
            self.static_slot.zero_()
            self.static_step.zero_()

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=self._stream):
                out_cap = self._step_fn(
                    self.static_input,
                    self.static_ring,
                    self.static_slot,
                    self.static_step,
                )
                self.static_output.copy_(out_cap)

            # Reset state after capture so step 0 starts clean
            self.static_ring.zero_()
            self.static_slot.zero_()
            self.static_step.zero_()
            self._mode = "cuda_graph"
        else:
            with torch.no_grad():
                out_probe = self._step_fn(
                    self.static_input,
                    self.static_ring,
                    self.static_slot,
                    self.static_step,
                )
            self.static_output = torch.empty_like(out_probe)
            self.static_ring.zero_()
            self.static_slot.zero_()
            self.static_step.zero_()
            self._graph = None
            self._mode = "cpu_replay"

        self._captured = True
        self._replays = 0
        self._total_steps = 0
        self._ring_pos = 0
        return self

    def reset(self) -> None:
        """Reset static ring buffer and counters in-place without reallocating any tensors."""
        if not self._captured:
            return
        assert self.static_ring is not None
        assert self.static_slot is not None
        assert self.static_step is not None
        self.static_ring.zero_()
        self.static_slot.zero_()
        self.static_step.zero_()
        self._replays = 0
        self._total_steps = 0
        self._ring_pos = 0

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """Execute 1 decode step using fixed static buffers and return the static output buffer."""
        if not self._captured:
            raise RuntimeError("BlackwellCUDAGraphDecoder.capture() must be called before step()")
        assert self.static_input is not None
        assert self.static_output is not None
        assert self.static_ring is not None
        assert self.static_slot is not None
        assert self.static_step is not None

        if tuple(x.shape) != tuple(self.static_input.shape):
            raise ValueError(
                f"Static shape mismatch: expected {tuple(self.static_input.shape)}, got {tuple(x.shape)}"
            )

        self.static_input.copy_(x)
        self.static_slot.fill_(self._ring_pos)
        self.static_step.fill_(self._total_steps)

        if self._mode == "cuda_graph" and self._graph is not None:
            self._graph.replay()
        else:
            with torch.no_grad():
                out = self._step_fn(
                    self.static_input,
                    self.static_ring,
                    self.static_slot,
                    self.static_step,
                )
                self.static_output.copy_(out)

        self._replays += 1
        self._total_steps += 1
        self._ring_pos = self._total_steps % self.ring_capacity
        return self.static_output

    def verify_parity(
        self,
        inputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        atol: float = 1e-5,
        rtol: float = 1e-5,
    ) -> dict[str, Any]:
        """Verify exact step-by-step parity between static replay and eager execution."""
        if not self._captured:
            raise RuntimeError("BlackwellCUDAGraphDecoder.capture() must be called before verify_parity()")
        assert self.static_ring is not None
        assert self.static_output is not None
        assert self.static_input is not None

        self.reset()
        ref_ring = torch.zeros_like(self.static_ring)
        ref_slot = torch.zeros((1,), device=ref_ring.device, dtype=torch.int64)
        ref_step = torch.zeros((1,), device=ref_ring.device, dtype=torch.int64)

        out_ptrs: set[int] = set()
        ring_ptrs: set[int] = set()
        in_ptrs: set[int] = set()
        max_abs_err = 0.0
        sum_abs_err = 0.0
        all_close = True

        for idx, x_t in enumerate(inputs):
            out_replay = self.step(x_t).clone()
            out_ptrs.add(int(self.static_output.data_ptr()))
            ring_ptrs.add(int(self.static_ring.data_ptr()))
            in_ptrs.add(int(self.static_input.data_ptr()))

            ref_slot.fill_(idx % self.ring_capacity)
            ref_step.fill_(idx)
            with torch.no_grad():
                out_ref = self._step_fn(x_t, ref_ring, ref_slot, ref_step)

            diff = (out_replay.to(torch.float32) - out_ref.to(torch.float32)).abs()
            step_max = float(diff.max().item())
            max_abs_err = max(max_abs_err, step_max)
            sum_abs_err += float(diff.mean().item())
            if not torch.allclose(out_replay, out_ref, atol=atol, rtol=rtol):
                all_close = False

        ring_diff = float((self.static_ring.to(torch.float32) - ref_ring.to(torch.float32)).abs().max().item())
        ring_close = bool(torch.allclose(self.static_ring, ref_ring, atol=atol, rtol=rtol))
        ptr_stable = (len(out_ptrs) <= 1) and (len(ring_ptrs) <= 1) and (len(in_ptrs) <= 1)

        return {
            "ok": bool(all_close and ring_close and ptr_stable),
            "mode": self._mode,
            "steps": len(inputs),
            "max_abs_err": max_abs_err,
            "mean_abs_err": sum_abs_err / float(max(len(inputs), 1)),
            "ring_max_abs_err": ring_diff,
            "static_ptr_stable": ptr_stable,
        }

    def stats(self) -> DecodeGraphStats:
        """Return static memory footprint and replay telemetry."""
        bufs = (
            self.static_input,
            self.static_output,
            self.static_ring,
            self.static_slot,
            self.static_step,
        )
        static_bytes = sum(int(t.numel()) * int(t.element_size()) for t in bufs if t is not None)
        return DecodeGraphStats(
            mode=self._mode,
            captured=self._captured,
            replays=self._replays,
            ring_capacity=self.ring_capacity,
            ring_pos=self._ring_pos,
            total_steps=self._total_steps,
            static_buffer_bytes=static_bytes,
            launches_per_step=1 if self._captured else 0,
        )


# =============================================================================
# 3. torch.library.custom_op + register_fake Meta Kernels for torch.compile(fullgraph=True)
# =============================================================================
_REGISTERED_OPS: dict[str, Any] = {}


def register_helix_blackwell_ops() -> dict[str, Any]:
    """Idempotently register Blackwell custom ops + FakeTensor meta kernels for torch.compile.

    Registered ops under `torch.ops.helix_blackwell`:
      - `fused_rmsnorm_rope_fwht(x, weight, cos, sin, signs, eps=1e-6, apply_fwht=True) -> Tensor`
      - `signed_fwht(x, signs=None) -> Tensor`
      - `ring_buffer_write(ring, slot, value) -> None` (mutates `ring` in-place)
    """
    if _REGISTERED_OPS:
        return dict(_REGISTERED_OPS)

    @torch.library.custom_op("helix_blackwell::fused_rmsnorm_rope_fwht", mutates_args=())
    def _op_fused_rmsnorm_rope_fwht(
        x: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        signs: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
        apply_fwht: bool = True,
    ) -> torch.Tensor:
        return triton_fused_rmsnorm_rope_fwht(
            x,
            weight=weight,
            cos=cos,
            sin=sin,
            signs=signs,
            eps=eps,
            apply_fwht=apply_fwht,
        )

    @_op_fused_rmsnorm_rope_fwht.register_fake
    def _fake_fused_rmsnorm_rope_fwht(
        x: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        signs: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
        apply_fwht: bool = True,
    ) -> torch.Tensor:
        d = x.shape[-1]
        if isinstance(d, int):
            torch._check(d >= 1 and (d & (d - 1)) == 0, lambda: f"head_dim must be power of 2, got {d}")
            if weight is not None:
                torch._check(
                    weight.ndim == 1 and weight.shape[0] == d,
                    lambda: f"weight shape mismatch for head_dim={d}",
                )
            if signs is not None:
                torch._check(
                    signs.ndim == 1 and signs.shape[0] == d,
                    lambda: f"signs shape mismatch for head_dim={d}",
                )
        if (cos is None) != (sin is None):
            torch._check(False, lambda: "cos and sin must both be provided or both None")
        if cos is not None and sin is not None:
            torch._check(cos.shape == sin.shape, lambda: "cos and sin must share exact shape")
        return torch.empty_like(x)

    @torch.library.custom_op("helix_blackwell::signed_fwht", mutates_args=())
    def _op_signed_fwht(
        x: torch.Tensor,
        signs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = x
        if signs is not None:
            h = h * signs.to(device=x.device, dtype=x.dtype)
        return fwht_torch(h)

    @_op_signed_fwht.register_fake
    def _fake_signed_fwht(
        x: torch.Tensor,
        signs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        d = x.shape[-1]
        if isinstance(d, int):
            torch._check(d >= 1 and (d & (d - 1)) == 0, lambda: f"head_dim must be power of 2, got {d}")
            if signs is not None:
                torch._check(
                    signs.ndim == 1 and signs.shape[0] == d,
                    lambda: f"signs shape mismatch for head_dim={d}",
                )
        return torch.empty_like(x)

    @torch.library.custom_op("helix_blackwell::ring_buffer_write", mutates_args=("ring",))
    def _op_ring_buffer_write(
        ring: torch.Tensor,
        slot: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        idx = torch.remainder(slot.reshape(1).to(device=ring.device, dtype=torch.int64), int(ring.shape[0]))
        ring.index_copy_(0, idx, value.unsqueeze(0).to(device=ring.device, dtype=ring.dtype))

    @_op_ring_buffer_write.register_fake
    def _fake_ring_buffer_write(
        ring: torch.Tensor,
        slot: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        torch._check(ring.ndim >= 2, lambda: "ring must have ndim >= 2")
        torch._check(
            tuple(ring.shape[1:]) == tuple(value.shape),
            lambda: f"ring slot shape {tuple(ring.shape[1:])} != value shape {tuple(value.shape)}",
        )
        return None

    _REGISTERED_OPS["fused_rmsnorm_rope_fwht"] = torch.ops.helix_blackwell.fused_rmsnorm_rope_fwht
    _REGISTERED_OPS["signed_fwht"] = torch.ops.helix_blackwell.signed_fwht
    _REGISTERED_OPS["ring_buffer_write"] = torch.ops.helix_blackwell.ring_buffer_write
    return dict(_REGISTERED_OPS)


__all__ = [
    "TRITON_AVAILABLE",
    "TRITON_VERSION",
    "DecodeGraphStats",
    "BlackwellCUDAGraphDecoder",
    "_triton_fused_rmsnorm_rope_fwht_impl",
    "estimate_fused_hbm_traffic_bytes",
    "is_triton_fused_rmsnorm_rope_fwht_eligible",
    "reference_rmsnorm_rope_fwht",
    "register_helix_blackwell_ops",
    "triton_fused_rmsnorm_rope_fwht",
]
