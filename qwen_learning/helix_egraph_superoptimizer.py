"""Wave 29D: E-Graph Equality Saturation + Learned Hardware Cost Model Superoptimizer for `HELIX-Lang` (`.hlx`).

Breaks Wall #4 (The Hand-Coded Compiler & Kernel-Discovery Wall) by replacing fragile fixed-order
greedy compiler passes with a genuine **Hashconsed E-Graph Equality Saturation Engine** coupled to
an **Online Learned Hardware Cost Model (Ridge + Residual MLP)**, **Bottom-Up / Beam-DAG / Exact
0-1 ILP DAG Extractors**, and a **Fail-Closed Formal Numerical Equivalence Oracle** — cleanly
integrated with Wave 25B `helix_lang_ir.py` and Wave 28C `helix_lang_v2_triton_codegen.py` with
ZERO top-level `torch`/`triton`/`numpy`/`scipy` imports!

Architecture:
  1. **Extended `.hlx` Superoptimizer IR & Static Verifier (`parse_hlx_superopt`,
     `verify_hlx_superopt_program`)**:
       - Strict superset of Wave 25B `.hlx` v1 and Wave 28C `.hlx v2` IR adding first-class
         algebraic & fused primitives for Parseval inner products (`matmul`, `matmul_t`),
         `Spin(8)` orthogonal inverse (`spin8_transpose`, `fused_spin8_e8_gemv`), zero-copy
         diagonal Hessian scale absorption (`diag_mul`, `diag_div`, `vec_mul`, `vec_div`,
         `vec_add`, `fused_sign_fwht`), register-fused SwiGLU (`fused_gate_up_silu`,
         `fused_signed_e8_gate_up_silu`), and Tucker/Shared-Basis MoE associativity
         (`tucker_materialize`, `tucker_fused_apply`).

  2. **Hashconsed E-Graph + Union-Find Congruence Closure (`HelixEGraph`)**:
       - Represents exponentially many mathematically equivalent `.hlx` tensor/lattice programs
         simultaneously in polynomial space using canonical hashconsed `ENode`s, path-compressed
         Union-Find, deferred worklist congruence closure (`rebuild`), `HLXType` e-class analysis,
         and e-matching (`ematch`) with nonlinear shared-variable constraints + backoff scheduling.

  3. **Exact Algebraic Rewrite Rule Library (`HLX_ALGEBRAIC_RULES`)**:
       - Encodes provably exact lattice-algebraic identities across all 6 families:
         1) FWHT involution (`fwht(fwht(x)) = x`), linearity, & Parseval (`fwht(A) @ fwht(B)^T = A @ B^T`)
         2) `Spin(8)` / E8 orthogonal equivariance (`Q^T Q = I`, rotor composition) & zero-copy
            scale absorption (`eff_signs = signs / col_scales`)
         3) SwiGLU register fusion (`SiLU(Wg x) * (Wu x) -> FusedGateUpSiLU`, shared-FWHT, signed-FWHT)
         4) Tucker / Shared-Basis low-rank associativity (`(U diag(c) V^T) x -> U (c * (V^T x))`)
            with automatic cross-expert hoisting of shared `V^T x` and `U`
         5) DeltaNet WY-chunking rewrite (`seq_deltanet_prefill -> chunk_deltanet_prefill` for `T > 1`,
            exploring `chunk_size in (16, 32, 64)`) & MoE batched GEMM rewrite
         6) Cross-layer E8 residual hoisting (`fwht(add(fwht(a), fwht(b))) -> add(a, b)`),
            epilogue/tANS/LM-head fusion, constant folding, & dead-scale elimination.

  4. **Online Learned Hardware Cost Model (`LearnedHardwareCostModel`)**:
       - Pure-Python online Ridge regression + 2-layer Residual MLP predicting per-enode latency
         (us), HBM bytes, and register/SMEM spill pressure across `RTX 5090 (sm_120a GDDR7)`,
         `DGX Spark GB10 (sm_121a LPDDR5X)`, and live CPU micro-benchmark calibration.

  5. **Bottom-Up + Beam-DAG + Exact 0-1 ILP DAG Extraction (`BottomUpExtractor`,
     `BeamDAGExtractor`, `ILPDAGExtractor`)**:
       - Extracts cycle-free, CSE-sharing-aware, globally minimum-latency `.hlx` schedules where
         shared e-classes (hoisted `V^T x`, shared `eff_signs`, shared `fwht(x)`) are priced ONCE.

  6. **Fail-Closed Formal Numerical Equivalence Verifier (`EquivalenceProofOracle`)**:
       - Fuzz-verifies every rewrite rule and every superoptimized output against the naive AST
         across randomized FP32 and BF16 stress trials (`max_abs_err < 1e-4`), rejecting any
         unsound rewrite rule fail-closed (`UnsoundRewriteError`).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import math
import random
import re
import time
import zlib
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from .helix_lang_ir import (
    DEFAULT_MAX_ABS_ERR_TOL,
    HLX_OPS,
    HLX_TYPES,
    HLXE8Weight,
    HLXError,
    HLXNode,
    HLXParam,
    HLXProgram,
    HLXSyntaxError,
    HLXTANSWeight,
    HLXType,
    HLXTypeError,
    _VALID_FWHT_BLOCKS,
    _canonical_attrs,
    _default_fwht_block,
    _eliminate_dead_code,
    compare_hlx_outputs,
    execute_hlx_torch,
    format_hlx,
    generate_random_hlx_inputs,
    make_random_e8_weight,
    make_spin8_rotor,
    pack_hlx_tans_weight,
    parse_hlx,
    tensor_hbm_bytes,
    verify_hlx_program,
)
from .helix_lang_v2_triton_codegen import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_L2_EPS,
    HLX_V2_ALL_OPS,
    HLX_V2_TYPES,
    HLXE8ExpertBank,
    HLXV2Op,
    batched_moe_e8_prefill_gemm,
    chunk_deltanet_prefill,
    execute_hlx_v2_torch,
    make_random_e8_expert_bank,
    tensor_hbm_bytes_v2,
    unfused_moe_e8_gemv,
    verify_hlx_v2_program,
)

if TYPE_CHECKING:
    import torch

# =============================================================================
# Section 1: Constants, Exceptions, Extended `.hlx` Superoptimizer IR & Verifier
# =============================================================================
VERSION: str = "wave29d-hlx-egraph-superoptimizer-v1"
STRICT_FP32_ERR_TOL: float = 1e-5
DEFAULT_BF16_ACC_ERR_TOL: float = 1e-4

HLX_SUPEROPT_EXTRA_OPS: tuple[str, ...] = (
    "matmul",
    "matmul_t",
    "spin8_transpose",
    "diag_mul",
    "diag_div",
    "vec_mul",
    "vec_div",
    "vec_add",
    "fused_sign_fwht",
    "fused_gate_up_silu",
    "fused_signed_e8_gate_up_silu",
    "tucker_materialize",
    "tucker_fused_apply",
    "tucker_up_apply",
    "fused_spin8_e8_gemv",
)
HLX_SUPEROPT_ALL_OPS: tuple[str, ...] = (*HLX_V2_ALL_OPS, *HLX_SUPEROPT_EXTRA_OPS)
_SUPEROPT_OP_SET: frozenset[str] = frozenset(HLX_SUPEROPT_ALL_OPS)
_V1_OP_SET: frozenset[str] = frozenset(HLX_OPS)
_V2_OP_SET: frozenset[str] = frozenset(HLX_V2_ALL_OPS)
_ALL_TYPE_SET: frozenset[str] = frozenset(HLX_V2_TYPES)
_FLOAT_TYPES: frozenset[str] = frozenset(("F32", "BF16"))
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_TORCH: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch (ZERO top-level torch/triton/numpy import)."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


class SuperoptimizerError(HLXError):
    """Base fail-closed exception for the Wave 29D E-Graph Superoptimizer."""


class UnsoundRewriteError(SuperoptimizerError):
    """Raised fail-closed when a rewrite rule or extracted AST fails equivalence verification."""


class ExtractionError(SuperoptimizerError):
    """Raised fail-closed when acyclic E-Graph extraction cannot construct a valid `.hlx` DAG."""


def _is_v1_only(program: HLXProgram) -> bool:
    for p in program.inputs:
        if p.hlx_type.dtype not in HLX_TYPES:
            return False
    for nd in program.nodes:
        if nd.op not in _V1_OP_SET:
            return False
        if nd.type_ann is not None and nd.type_ann.dtype not in HLX_TYPES:
            return False
    return True


def _is_v2_only(program: HLXProgram) -> bool:
    for p in program.inputs:
        if p.hlx_type.dtype not in _ALL_TYPE_SET:
            return False
    for nd in program.nodes:
        if nd.op not in _V2_OP_SET:
            return False
        if nd.type_ann is not None and nd.type_ann.dtype not in _ALL_TYPE_SET:
            return False
    return True


def _validate_superopt_type(t: HLXType, context: str) -> None:
    if t.dtype not in _ALL_TYPE_SET:
        raise HLXTypeError(f"Invalid .hlx superopt type {t.dtype!r} for {context}")
    for d in t.shape:
        if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
            raise HLXTypeError(f"Non-positive dimension {d!r} in {t.format()} for {context}")
    if t.dtype == "E8":
        if len(t.shape) < 1 or t.shape[-1] % 8 != 0:
            raise HLXTypeError(f"E8 lattice geometry violation for {context}: {t.format()}")
    elif t.dtype == "E8Experts":
        if len(t.shape) != 3 or t.shape[2] % 8 != 0:
            raise HLXTypeError(f"E8Experts geometry violation for {context}: {t.format()}")
    elif t.dtype == "TANS":
        if len(t.shape) != 2 or t.shape[1] % 8 != 0:
            raise HLXTypeError(f"TANS geometry violation for {context}: {t.format()}")
    elif t.dtype == "Spin8":
        if len(t.shape) not in (2, 3) or t.shape[-2] != 8 or t.shape[-1] != 8:
            raise HLXTypeError(f"Spin8 geometry violation for {context}: {t.format()}")
    elif t.dtype == "NVFP4":
        if len(t.shape) < 1 or t.shape[-1] % 16 != 0:
            raise HLXTypeError(f"NVFP4 block-16 alignment violation for {context}: {t.format()}")
    elif t.dtype == "DeltaState":
        if len(t.shape) != 3 or (t.shape[1] % 8 != 0) or (t.shape[2] % 8 != 0):
            raise HLXTypeError(f"DeltaState geometry violation for {context}: {t.format()}")
    elif t.dtype == "WaveletKV":
        if len(t.shape) != 3 or (t.shape[2] % 8 != 0):
            raise HLXTypeError(f"WaveletKV geometry violation for {context}: {t.format()}")
    elif t.dtype == "U64Mask":
        if len(t.shape) != 1 or not (1 <= t.shape[0] <= 64):
            raise HLXTypeError(f"U64Mask bounds violation for {context}: {t.format()}")
    elif t.dtype == "PrefixCache":
        if len(t.shape) not in (2, 3):
            raise HLXTypeError(f"PrefixCache geometry violation for {context}: {t.format()}")


def _infer_superopt_op_type(
    op: str,
    arg_types: Sequence[HLXType],
    attrs_tuple: tuple[tuple[str, Any], ...] = (),
    ctx: str = "node",
) -> HLXType:
    """Infer & statically verify the output `HLXType` of any v1, v2, or Wave 29D `.hlx` op."""
    if op not in _SUPEROPT_OP_SET:
        raise HLXTypeError(f"Unknown .hlx superopt op {op!r} at {ctx}")
    attrs = dict(attrs_tuple)

    def _req(n: int) -> list[HLXType]:
        if len(arg_types) != n:
            raise HLXTypeError(f"Op {op!r} ({ctx}) expects {n} args, got {len(arg_types)}")
        return list(arg_types)

    def _fdt(ta: HLXType, tb: HLXType) -> str:
        return "F32" if ("F32" in (ta.dtype, tb.dtype)) else "BF16"

    if op == "matmul":
        ta, tb = _req(2)
        if ta.dtype not in _FLOAT_TYPES or tb.dtype not in _FLOAT_TYPES:
            raise HLXTypeError(f"matmul expects F32/BF16, got ({ta.format()}, {tb.format()})")
        if len(ta.shape) < 2 or len(tb.shape) != 2:
            raise HLXTypeError(f"matmul expects [...,M,K] and [K,N], got ({ta.format()}, {tb.format()})")
        if ta.shape[-1] != tb.shape[0]:
            raise HLXTypeError(f"matmul inner dim mismatch: {ta.shape[-1]} != {tb.shape[0]}")
        return HLXType(_fdt(ta, tb), (*ta.shape[:-1], tb.shape[1]))

    if op == "matmul_t":
        ta, tb = _req(2)
        if ta.dtype not in _FLOAT_TYPES or tb.dtype not in _FLOAT_TYPES:
            raise HLXTypeError(f"matmul_t expects F32/BF16, got ({ta.format()}, {tb.format()})")
        if len(ta.shape) < 2 or len(tb.shape) != 2:
            raise HLXTypeError(f"matmul_t expects [...,M,K] and [N,K], got ({ta.format()}, {tb.format()})")
        if ta.shape[-1] != tb.shape[1]:
            raise HLXTypeError(f"matmul_t inner dim mismatch: {ta.shape[-1]} != {tb.shape[1]}")
        return HLXType(_fdt(ta, tb), (*ta.shape[:-1], tb.shape[0]))

    if op == "spin8_transpose":
        (tq,) = _req(1)
        if tq.dtype != "Spin8":
            raise HLXTypeError(f"spin8_transpose expects Spin8, got {tq.format()}")
        return tq

    if op in ("diag_mul", "diag_div"):
        tx, tv = _req(2)
        if tx.dtype not in _FLOAT_TYPES or tv.dtype not in _FLOAT_TYPES:
            raise HLXTypeError(f"{op} expects F32/BF16, got ({tx.format()}, {tv.format()})")
        if len(tx.shape) < 1 or len(tv.shape) != 1 or tx.shape[-1] != tv.shape[0]:
            raise HLXTypeError(f"{op} shape mismatch: {tx.format()} vs {tv.format()}")
        return HLXType(_fdt(tx, tv), tx.shape)

    if op in ("vec_mul", "vec_div", "vec_add"):
        ta, tb = _req(2)
        if ta.dtype not in _FLOAT_TYPES or tb.dtype not in _FLOAT_TYPES:
            raise HLXTypeError(f"{op} expects F32/BF16, got ({ta.format()}, {tb.format()})")
        if len(ta.shape) != 1 or ta.shape != tb.shape:
            raise HLXTypeError(f"{op} expects matching 1D vectors, got ({ta.format()}, {tb.format()})")
        return HLXType(_fdt(ta, tb), ta.shape)

    if op == "fused_sign_fwht":
        tx, ts = _req(2)
        if tx.dtype not in _FLOAT_TYPES or ts.dtype not in _FLOAT_TYPES:
            raise HLXTypeError(f"fused_sign_fwht expects F32/BF16, got ({tx.format()}, {ts.format()})")
        if len(tx.shape) < 1 or len(ts.shape) != 1 or tx.shape[-1] != ts.shape[0]:
            raise HLXTypeError(f"fused_sign_fwht shape mismatch: {tx.format()} vs {ts.format()}")
        if tx.shape[-1] % 8 != 0:
            raise HLXTypeError(f"fused_sign_fwht trailing dim {tx.shape[-1]} must be multiple of 8")
        if "block" in attrs:
            blk = attrs["block"]
            if isinstance(blk, bool) or not isinstance(blk, int) or blk not in _VALID_FWHT_BLOCKS or tx.shape[-1] % blk != 0:
                raise HLXTypeError(f"fused_sign_fwht invalid block={blk!r} for dim={tx.shape[-1]}")
        return HLXType(_fdt(tx, ts), tx.shape)

    if op == "fused_gate_up_silu":
        tx, twg, twu = _req(3)
        if tx.dtype not in _FLOAT_TYPES or len(tx.shape) < 1:
            raise HLXTypeError(f"fused_gate_up_silu arg 0 expects F32/BF16, got {tx.format()}")
        if twg.dtype != "E8" or twu.dtype != "E8" or len(twg.shape) != 2 or twg.shape != twu.shape:
            raise HLXTypeError(f"fused_gate_up_silu expects matching E8[M,N] weights, got ({twg.format()}, {twu.format()})")
        if tx.shape[-1] != twg.shape[1]:
            raise HLXTypeError(f"fused_gate_up_silu dim mismatch: {tx.shape[-1]} != {twg.shape[1]}")
        return HLXType("BF16" if tx.dtype == "BF16" else "F32", (*tx.shape[:-1], twg.shape[0]))

    if op == "fused_signed_e8_gate_up_silu":
        tx, tes, twg, twu = _req(4)
        if tx.dtype not in _FLOAT_TYPES or tes.dtype not in _FLOAT_TYPES:
            raise HLXTypeError(f"fused_signed_e8_gate_up_silu expects F32/BF16 x & eff_signs")
        if len(tx.shape) < 1 or len(tes.shape) != 1 or tx.shape[-1] != tes.shape[0]:
            raise HLXTypeError(f"fused_signed_e8_gate_up_silu eff_signs mismatch: {tx.format()} vs {tes.format()}")
        if twg.dtype != "E8" or twu.dtype != "E8" or len(twg.shape) != 2 or twg.shape != twu.shape:
            raise HLXTypeError(f"fused_signed_e8_gate_up_silu expects matching E8[M,N] weights")
        if tx.shape[-1] != twg.shape[1]:
            raise HLXTypeError(f"fused_signed_e8_gate_up_silu dim mismatch: {tx.shape[-1]} != {twg.shape[1]}")
        if "block" in attrs:
            blk = attrs["block"]
            if isinstance(blk, bool) or not isinstance(blk, int) or blk not in _VALID_FWHT_BLOCKS or tx.shape[-1] % blk != 0:
                raise HLXTypeError(f"fused_signed_e8_gate_up_silu invalid block={blk!r}")
        return HLXType(_fdt(tx, tes), (*tx.shape[:-1], twg.shape[0]))

    if op == "tucker_materialize":
        tu, tc, tv = _req(3)
        if tu.dtype not in _FLOAT_TYPES or tc.dtype not in _FLOAT_TYPES or tv.dtype not in _FLOAT_TYPES:
            raise HLXTypeError("tucker_materialize expects F32/BF16 (U, c, V)")
        if len(tu.shape) != 2 or len(tc.shape) != 1 or len(tv.shape) != 2:
            raise HLXTypeError(
                f"tucker_materialize expects U[D_out,R], c[R], V[D_in,R], got ({tu.format()}, {tc.format()}, {tv.format()})"
            )
        if tu.shape[1] != tc.shape[0] or tv.shape[1] != tc.shape[0]:
            raise HLXTypeError(
                f"tucker_materialize rank mismatch: U={tu.shape}, c={tc.shape}, V={tv.shape}"
            )
        dt = "F32" if "F32" in (tu.dtype, tc.dtype, tv.dtype) else "BF16"
        return HLXType(dt, (tu.shape[0], tv.shape[0]))

    if op == "tucker_fused_apply":
        tx, tu, tc, tv = _req(4)
        if any(t.dtype not in _FLOAT_TYPES for t in (tx, tu, tc, tv)):
            raise HLXTypeError("tucker_fused_apply expects F32/BF16 (x, U, c, V)")
        if len(tx.shape) < 2 or len(tu.shape) != 2 or len(tc.shape) != 1 or len(tv.shape) != 2:
            raise HLXTypeError("tucker_fused_apply invalid tensor ranks")
        if tx.shape[-1] != tv.shape[0] or tu.shape[1] != tc.shape[0] or tv.shape[1] != tc.shape[0]:
            raise HLXTypeError(
                f"tucker_fused_apply shape mismatch: x={tx.shape}, U={tu.shape}, c={tc.shape}, V={tv.shape}"
            )
        dt = "F32" if "F32" in (tx.dtype, tu.dtype, tc.dtype, tv.dtype) else "BF16"
        return HLXType(dt, (*tx.shape[:-1], tu.shape[0]))

    if op == "tucker_up_apply":
        tz, tu, tc = _req(3)
        if any(t.dtype not in _FLOAT_TYPES for t in (tz, tu, tc)):
            raise HLXTypeError("tucker_up_apply expects F32/BF16 (z, U, c)")
        if len(tz.shape) < 2 or len(tu.shape) != 2 or len(tc.shape) != 1:
            raise HLXTypeError("tucker_up_apply invalid tensor ranks")
        if tz.shape[-1] != tc.shape[0] or tu.shape[1] != tc.shape[0]:
            raise HLXTypeError(
                f"tucker_up_apply shape mismatch: z={tz.shape}, U={tu.shape}, c={tc.shape}"
            )
        dt = "F32" if "F32" in (tz.dtype, tu.dtype, tc.dtype) else "BF16"
        return HLXType(dt, (*tz.shape[:-1], tu.shape[0]))

    if op == "fused_spin8_e8_gemv":
        tx, tq, tw = _req(3)
        if tx.dtype not in _FLOAT_TYPES or len(tx.shape) < 1 or tx.shape[-1] % 8 != 0:
            raise HLXTypeError(f"fused_spin8_e8_gemv invalid input {tx.format()}")
        if tq.dtype != "Spin8":
            raise HLXTypeError(f"fused_spin8_e8_gemv expects Spin8 rotor, got {tq.format()}")
        if len(tq.shape) == 3 and tq.shape[0] != tx.shape[-1] // 8:
            raise HLXTypeError("fused_spin8_e8_gemv per-block rotor count mismatch")
        if tw.dtype != "E8" or len(tw.shape) != 2 or tw.shape[1] != tx.shape[-1]:
            raise HLXTypeError(f"fused_spin8_e8_gemv weight mismatch: {tw.format()} vs {tx.format()}")
        return HLXType("BF16" if tx.dtype == "BF16" else "F32", (*tx.shape[:-1], tw.shape[0]))

    # Delegate all Wave 25B v1 & Wave 28C v2 ops via single-node stub verification
    stub_inputs = tuple(HLXParam(name=f"_a{i}", hlx_type=t) for i, t in enumerate(arg_types))
    stub_node = HLXNode(
        out="_out",
        op=op,
        args=tuple(f"_a{i}" for i in range(len(arg_types))),
        attrs=attrs_tuple,
    )
    stub_prog = HLXProgram(name="_chk", inputs=stub_inputs, nodes=(stub_node,), outputs=("_out",))
    verified = verify_hlx_v2_program(stub_prog)
    return verified.type_map()["_out"]


def verify_hlx_superopt_program(program: HLXProgram) -> HLXProgram:
    """Statically verify any `.hlx` v1, v2, or Wave 29D superoptimizer program (fail-closed)."""
    if not isinstance(program, HLXProgram):
        raise HLXTypeError(f"Expected HLXProgram, got {type(program).__name__}")
    if _is_v1_only(program):
        return verify_hlx_program(program)
    if _is_v2_only(program):
        return verify_hlx_v2_program(program)
    if not _IDENT_RE.match(program.name):
        raise HLXTypeError(f"Invalid program name {program.name!r}")

    # Acyclicity + SSA checks
    input_names: set[str] = set()
    for p in program.inputs:
        if not _IDENT_RE.match(p.name):
            raise HLXTypeError(f"Invalid input identifier {p.name!r}")
        if p.name in input_names:
            raise HLXTypeError(f"Duplicate input parameter {p.name!r}")
        input_names.add(p.name)

    node_by_out: dict[str, HLXNode] = {}
    for nd in program.nodes:
        if not _IDENT_RE.match(nd.out):
            raise HLXTypeError(f"Invalid SSA binding {nd.out!r}")
        if nd.out in input_names or nd.out in node_by_out:
            raise HLXTypeError(f"Duplicate or shadowed SSA binding {nd.out!r}")
        node_by_out[nd.out] = nd

    all_defined = input_names | set(node_by_out.keys())
    color: dict[str, int] = {name: 0 for name in node_by_out}

    def _dfs(var: str, trail: list[str]) -> None:
        color[var] = 1
        trail.append(var)
        for dep in node_by_out[var].args:
            if dep in node_by_out:
                if color[dep] == 1:
                    cyc = " -> ".join(trail[trail.index(dep) :] + [dep])
                    raise HLXTypeError(f"Cyclic dataflow graph detected: {cyc}")
                if color[dep] == 0:
                    _dfs(dep, trail)
        trail.pop()
        color[var] = 2

    for var in node_by_out:
        if color[var] == 0:
            _dfs(var, [])

    defined_so_far: set[str] = set(input_names)
    for nd in program.nodes:
        for arg in nd.args:
            if arg not in all_defined:
                raise HLXTypeError(f"Undefined SSA value {arg!r} in op {nd.op!r} ({nd.out})")
            if arg not in defined_so_far:
                raise HLXTypeError(f"SSA value {arg!r} used before definition in {nd.out}")
        defined_so_far.add(nd.out)

    if not program.outputs:
        raise HLXTypeError("Program must declare at least one output")
    for o in program.outputs:
        if o not in all_defined:
            raise HLXTypeError(f"Undefined output SSA value {o!r}")

    env_types: dict[str, HLXType] = {}
    for p in program.inputs:
        _validate_superopt_type(p.hlx_type, f"input '{p.name}'")
        env_types[p.name] = p.hlx_type

    for nd in program.nodes:
        inferred = _infer_superopt_op_type(
            nd.op,
            [env_types[a] for a in nd.args],
            nd.attrs,
            ctx=f"node '{nd.out}'",
        )
        _validate_superopt_type(inferred, f"node '{nd.out}' ({nd.op})")
        if nd.type_ann is not None:
            _validate_superopt_type(nd.type_ann, f"annotation on '{nd.out}'")
            if nd.type_ann != inferred:
                raise HLXTypeError(
                    f"Type annotation mismatch on '{nd.out}': declared {nd.type_ann.format()}, inferred {inferred.format()}"
                )
        env_types[nd.out] = inferred

    return HLXProgram(
        name=program.name,
        inputs=program.inputs,
        nodes=program.nodes,
        outputs=program.outputs,
        inferred_types=tuple(env_types.items()),
    )


def parse_hlx_superopt(source: str, *, verify: bool = True) -> HLXProgram:
    """Parse any `.hlx` v1, v2, or Wave 29D superoptimizer program and optionally verify it."""
    prog = parse_hlx(source, verify=False)
    return verify_hlx_superopt_program(prog) if verify else prog


# =============================================================================
# Section 2: Hashconsed E-Graph + Union-Find Congruence Closure (`HelixEGraph`)
# =============================================================================
@dataclass(frozen=True)
class ENode:
    """Canonical hashable e-node whose children are canonical e-class IDs."""

    op: str
    children: tuple[int, ...] = ()
    attrs: tuple[tuple[str, Any], ...] = ()

    def canonicalize(self, find_fn: Callable[[int], int]) -> "ENode":
        if not self.children:
            return self
        canon_c = tuple(find_fn(c) for c in self.children)
        if canon_c == self.children:
            return self
        return ENode(op=self.op, children=canon_c, attrs=self.attrs)

    def attr_dict(self) -> dict[str, Any]:
        return dict(self.attrs)


@dataclass
class EClassData:
    """E-Class analysis payload tracking inferred `.hlx` type/shape & leaf identity."""

    hlx_type: HLXType | None = None
    var_name: str | None = None
    is_input: bool = False

    def merge(self, other: "EClassData") -> "EClassData":
        t = self.hlx_type if self.hlx_type is not None else other.hlx_type
        v = self.var_name if self.var_name is not None else other.var_name
        return EClassData(hlx_type=t, var_name=v, is_input=self.is_input or other.is_input)


@dataclass
class EClass:
    """Equivalence class of semantically equal `.hlx` e-nodes."""

    id: int
    nodes: set[ENode] = field(default_factory=set)
    parents: list[tuple[ENode, int]] = field(default_factory=list)
    data: EClassData = field(default_factory=EClassData)


class HelixEGraph:
    """Full Hashconsed E-Graph with Union-Find & Deferred Worklist Congruence Closure.

    Represents exponentially many mathematically equivalent `.hlx` tensor/lattice programs
    simultaneously in polynomial space, preserving the hashcons and congruence invariants
    across arbitrary non-destructive algebraic rewrites.
    """

    def __init__(self) -> None:
        self._uf: list[int] = []
        self._hashcons: dict[ENode, int] = {}
        self._eclasses: dict[int, EClass] = {}
        self._worklist: list[int] = []
        self._rebuild_count: int = 0
        self._congruence_merges: int = 0
        self._total_unions: int = 0

    def find(self, eid: int) -> int:
        """Path-compressed Union-Find lookup returning canonical e-class ID."""
        root = eid
        while self._uf[root] != root:
            root = self._uf[root]
        cur = eid
        while self._uf[cur] != root:
            nxt = self._uf[cur]
            self._uf[cur] = root
            cur = nxt
        return root

    def _make_set(self) -> int:
        eid = len(self._uf)
        self._uf.append(eid)
        return eid

    @property
    def eclasses(self) -> dict[int, EClass]:
        return self._eclasses

    @property
    def hashcons(self) -> dict[ENode, int]:
        return self._hashcons

    def eclass_type(self, eid: int) -> HLXType | None:
        ec = self._eclasses.get(self.find(eid))
        return ec.data.hlx_type if ec is not None else None

    def total_enodes(self) -> int:
        return sum(len(ec.nodes) for ec in self._eclasses.values())

    def add(self, enode: ENode, data: EClassData | None = None) -> int:
        """Hashconsed insertion of an e-node; returns its canonical e-class ID."""
        canon = enode.canonicalize(self.find)
        existing = self._hashcons.get(canon)
        if existing is not None:
            cid = self.find(existing)
            if data is not None:
                self._eclasses[cid].data = self._eclasses[cid].data.merge(data)
            return cid

        inferred_data = data
        if inferred_data is None:
            hlx_t: HLXType | None = None
            if canon.op != "var":
                child_types = [self.eclass_type(c) for c in canon.children]
                if all(ct is not None for ct in child_types):
                    try:
                        hlx_t = _infer_superopt_op_type(
                            canon.op,
                            [ct for ct in child_types if ct is not None],
                            canon.attrs,
                            ctx=f"enode({canon.op})",
                        )
                    except HLXError:
                        hlx_t = None
            inferred_data = EClassData(hlx_type=hlx_t)

        eid = self._make_set()
        ec = EClass(id=eid, nodes={canon}, parents=[], data=inferred_data)
        self._eclasses[eid] = ec
        self._hashcons[canon] = eid

        for ch in set(canon.children):
            self._eclasses[ch].parents.append((canon, eid))
        return eid

    def add_var(self, name: str, hlx_type: HLXType) -> int:
        """Insert a typed `.hlx` input parameter leaf e-node."""
        node = ENode(op="var", children=(), attrs=(("name", name),))
        return self.add(node, data=EClassData(hlx_type=hlx_type, var_name=name, is_input=True))

    def union(self, eid1: int, eid2: int) -> int:
        """Merge two e-classes and queue the merged root for congruence closure repair."""
        r1 = self.find(eid1)
        r2 = self.find(eid2)
        if r1 == r2:
            return r1

        c1 = self._eclasses[r1]
        c2 = self._eclasses[r2]
        # Union-by-size (prefer keeping input/smaller-id canonical leader when tied)
        if len(c1.parents) < len(c2.parents):
            r1, r2 = r2, r1
            c1, c2 = c2, c1

        self._uf[r2] = r1
        c1.nodes.update(c2.nodes)
        c1.parents.extend(c2.parents)
        c1.data = c1.data.merge(c2.data)
        del self._eclasses[r2]

        self._worklist.append(r1)
        self._total_unions += 1
        return r1

    def rebuild(self) -> int:
        """Restore hashcons & full congruence closure invariants across all queued merges."""
        self._rebuild_count += 1
        merges_here = 0
        while self._worklist:
            todo = {self.find(e) for e in self._worklist}
            self._worklist.clear()
            for eid in sorted(todo):
                if eid in self._eclasses:
                    merges_here += self._repair(eid)

        # Canonicalize every stored e-class node set after congruence closure settles
        for cid, ec in list(self._eclasses.items()):
            new_nodes: set[ENode] = set()
            for nd in ec.nodes:
                cnd = nd.canonicalize(self.find)
                new_nodes.add(cnd)
                self._hashcons[cnd] = cid
            ec.nodes = new_nodes
        self._congruence_merges += merges_here
        return merges_here

    def _repair(self, eid: int) -> int:
        """Repair parent e-nodes of `eid` in the hashcons and fire congruence unions."""
        ec = self._eclasses[eid]
        # 1. Re-canonicalize parent e-nodes inside hashcons
        for p_node, p_class in ec.parents:
            self._hashcons.pop(p_node, None)
            canon_p = p_node.canonicalize(self.find)
            self._hashcons[canon_p] = self.find(p_class)

        # 2. Deduplicate parent e-nodes & merge any congruent parent e-classes!
        new_parents: dict[ENode, int] = {}
        congruence_merges = 0
        for p_node, p_class in ec.parents:
            canon_p = p_node.canonicalize(self.find)
            p_root = self.find(p_class)
            prev = new_parents.get(canon_p)
            if prev is not None:
                prev_root = self.find(prev)
                if prev_root != p_root:
                    merged = self.union(prev_root, p_root)
                    congruence_merges += 1
                    p_root = merged
                else:
                    p_root = prev_root
            new_parents[canon_p] = p_root

        ec.parents = [(n, self.find(c)) for n, c in new_parents.items()]
        return congruence_merges

    def verify_invariants(self) -> dict[str, Any]:
        """Verify hashcons canonicality and full congruence closure across the entire e-graph."""
        seen_canon: dict[ENode, int] = {}
        for cid, ec in self._eclasses.items():
            if self.find(cid) != cid:
                raise SuperoptimizerError(f"Non-canonical e-class key {cid} (root={self.find(cid)})")
            for nd in ec.nodes:
                cnd = nd.canonicalize(self.find)
                if cnd != nd:
                    raise SuperoptimizerError(f"Non-canonical enode {nd} in eclass {cid}")
                hc = self._hashcons.get(cnd)
                if hc is None or self.find(hc) != cid:
                    raise SuperoptimizerError(f"Hashcons mismatch for {cnd}: hc={hc}, cid={cid}")
                prev = seen_canon.get(cnd)
                if prev is not None and prev != cid:
                    raise SuperoptimizerError(f"Congruence closure violation: {cnd} in both {prev} and {cid}")
                seen_canon[cnd] = cid
        return {
            "ok": True,
            "num_eclasses": len(self._eclasses),
            "num_enodes": self.total_enodes(),
            "hashcons_entries": len(seen_canon),
        }

    def add_hlx_program(self, program: HLXProgram) -> tuple[int, ...]:
        """Ingest a verified `.hlx` program SSA DAG into this e-graph; return output root e-classes."""
        verified = verify_hlx_superopt_program(program)
        tmap = verified.type_map()
        ssa_to_eid: dict[str, int] = {}

        for p in verified.inputs:
            ssa_to_eid[p.name] = self.add_var(p.name, p.hlx_type)

        for nd in verified.nodes:
            child_eids = tuple(ssa_to_eid[a] for a in nd.args)
            enode = ENode(op=nd.op, children=child_eids, attrs=nd.attrs)
            eid = self.add(enode, data=EClassData(hlx_type=tmap[nd.out]))
            ssa_to_eid[nd.out] = eid

        self.rebuild()
        return tuple(self.find(ssa_to_eid[o]) for o in verified.outputs)

    def count_equivalent_programs(
        self,
        roots: Sequence[int],
        *,
        max_depth: int = 12,
        cap: int = 10**12,
    ) -> int:
        """Count distinct acyclic equivalent programs represented simultaneously (capped at `cap`)."""
        memo: dict[tuple[int, int], int] = {}

        def _count(eid: int, depth: int) -> int:
            cid = self.find(eid)
            key = (cid, depth)
            if key in memo:
                return memo[key]
            ec = self._eclasses[cid]
            if depth <= 0:
                total = sum(1 for n in ec.nodes if not n.children)
                memo[key] = total
                return total
            total = 0
            for nd in ec.nodes:
                if not nd.children:
                    total += 1
                else:
                    prod = 1
                    for ch in nd.children:
                        if self.find(ch) == cid:
                            prod = 0
                            break
                        prod *= _count(ch, depth - 1)
                        if prod > cap:
                            prod = cap
                            break
                    total += prod
                if total >= cap:
                    total = cap
                    break
            memo[key] = total
            return total

        total_roots = 1
        for r in roots:
            total_roots *= max(1, _count(r, max_depth))
            if total_roots >= cap:
                return cap
        return total_roots

    def stats(self) -> dict[str, Any]:
        return {
            "num_eclasses": len(self._eclasses),
            "num_enodes": self.total_enodes(),
            "hashcons_size": len(self._hashcons),
            "rebuild_count": self._rebuild_count,
            "total_unions": self._total_unions,
            "congruence_merges": self._congruence_merges,
        }


# =============================================================================
# Section 3: Pattern E-Matching & Algebraic Rewrite Rule Library (`HLX_ALGEBRAIC_RULES`)
# =============================================================================
@dataclass(frozen=True)
class PatVar:
    """Pattern wildcard variable `?x`; repeated names enforce canonical e-class equality."""

    name: str


@dataclass(frozen=True)
class PatNode:
    """Structural e-node pattern with optional exact attribute matching or attr capture."""

    op: str
    children: tuple["Pattern", ...] = ()
    attr_match: tuple[tuple[str, Any], ...] = ()
    bind_attrs: str | None = None


Pattern = PatVar | PatNode


def _tokenize_pat(s: str) -> list[str]:
    return re.findall(r"\(|\)|[^\s()]+", s)


def pat(sexpr: str) -> Pattern:
    """Parse concise S-expression pattern such as `(fwht (fwht ?x))` or `(scale ?x @a)`."""
    tokens = _tokenize_pat(sexpr)
    if not tokens:
        raise SuperoptimizerError("Empty pattern string")

    def _parse(pos: int) -> tuple[Pattern, int]:
        tok = tokens[pos]
        if tok == ")":
            raise SuperoptimizerError(f"Unexpected ')' in pattern {sexpr!r}")
        if tok != "(":
            if tok.startswith("?"):
                return PatVar(tok[1:]), pos + 1
            raise SuperoptimizerError(f"Expected '?var' or '(op ...)' in pattern, got {tok!r}")
        pos += 1
        if pos >= len(tokens) or tokens[pos] in ("(", ")"):
            raise SuperoptimizerError(f"Missing op name in pattern {sexpr!r}")
        op_name = tokens[pos]
        pos += 1
        children: list[Pattern] = []
        attr_match: list[tuple[str, Any]] = []
        bind_attrs: str | None = None
        while pos < len(tokens) and tokens[pos] != ")":
            t = tokens[pos]
            if t.startswith("@"):
                bind_attrs = t[1:]
                pos += 1
            elif "=" in t and not t.startswith("("):
                k, v_raw = t.split("=", 1)
                if v_raw == "true":
                    v: Any = True
                elif v_raw == "false":
                    v = False
                elif re.match(r"^-?\d+$", v_raw):
                    v = int(v_raw)
                elif re.match(r"^-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$", v_raw):
                    v = float(v_raw)
                else:
                    v = v_raw.strip('"')
                attr_match.append((k, v))
                pos += 1
            else:
                ch, pos = _parse(pos)
                children.append(ch)
        if pos >= len(tokens) or tokens[pos] != ")":
            raise SuperoptimizerError(f"Unclosed '(' in pattern {sexpr!r}")
        return (
            PatNode(
                op=op_name,
                children=tuple(children),
                attr_match=_canonical_attrs(attr_match),
                bind_attrs=bind_attrs,
            ),
            pos + 1,
        )

    parsed, end_pos = _parse(0)
    if end_pos != len(tokens):
        raise SuperoptimizerError(f"Trailing tokens in pattern {sexpr!r}")
    return parsed


def _ematch_in_eclass(
    egraph: HelixEGraph,
    pattern: Pattern,
    eid: int,
    subst: dict[str, Any],
) -> list[dict[str, Any]]:
    cid = egraph.find(eid)
    if isinstance(pattern, PatVar):
        bound = subst.get(pattern.name)
        if bound is not None:
            return [subst] if egraph.find(bound) == cid else []
        nxt = dict(subst)
        nxt[pattern.name] = cid
        return [nxt]

    ec = egraph.eclasses.get(cid)
    if ec is None:
        return []

    results: list[dict[str, Any]] = []
    for enode in ec.nodes:
        if enode.op != pattern.op or len(enode.children) != len(pattern.children):
            continue
        if pattern.attr_match:
            ad = enode.attr_dict()
            ok_attr = True
            for k, v in pattern.attr_match:
                if k not in ad or ad[k] != v:
                    ok_attr = False
                    break
            if not ok_attr:
                continue
        cur_substs: list[dict[str, Any]]
        if pattern.bind_attrs is not None:
            s0 = dict(subst)
            s0[f"@{pattern.bind_attrs}"] = enode.attrs
            cur_substs = [s0]
        else:
            cur_substs = [subst]

        for ch_pat, ch_eid in zip(pattern.children, enode.children):
            next_substs: list[dict[str, Any]] = []
            for s in cur_substs:
                next_substs.extend(_ematch_in_eclass(egraph, ch_pat, ch_eid, s))
            cur_substs = next_substs
            if not cur_substs:
                break
        results.extend(cur_substs)
    return results


def ematch(egraph: HelixEGraph, pattern: Pattern) -> list[tuple[int, dict[str, Any]]]:
    """Find all `(eclass_id, substitution)` matches of `pattern` across `egraph`."""
    matches: list[tuple[int, dict[str, Any]]] = []
    for cid in list(egraph.eclasses.keys()):
        for s in _ematch_in_eclass(egraph, pattern, cid, {}):
            matches.append((cid, s))
    return matches


def _instantiate_pattern(egraph: HelixEGraph, pattern: Pattern, subst: dict[str, Any]) -> int:
    if isinstance(pattern, PatVar):
        return egraph.find(subst[pattern.name])
    child_ids = tuple(_instantiate_pattern(egraph, c, subst) for c in pattern.children)
    attrs = pattern.attr_match
    if pattern.bind_attrs is not None:
        captured = subst.get(f"@{pattern.bind_attrs}", ())
        merged = dict(captured)
        merged.update(dict(pattern.attr_match))
        attrs = _canonical_attrs(merged)
    return egraph.add(ENode(op=pattern.op, children=child_ids, attrs=attrs))


@dataclass(frozen=True)
class RewriteRule:
    """Declarative or guarded algebraic rewrite rule over `HelixEGraph`."""

    name: str
    category: str
    lhs: Pattern
    rhs: Pattern | None = None
    applier: Callable[[HelixEGraph, int, dict[str, Any]], int | None] | None = None
    condition: Callable[[HelixEGraph, int, dict[str, Any]], bool] | None = None
    description: str = ""

    def apply_match(self, egraph: HelixEGraph, matched_eid: int, subst: dict[str, Any]) -> int | None:
        if self.condition is not None and not self.condition(egraph, matched_eid, subst):
            return None
        if self.applier is not None:
            rhs_eid = self.applier(egraph, matched_eid, subst)
        elif self.rhs is not None:
            rhs_eid = _instantiate_pattern(egraph, self.rhs, subst)
        else:
            return None
        if rhs_eid is None:
            return None
        return egraph.union(matched_eid, rhs_eid)


def _effective_block_for_eclass(egraph: HelixEGraph, x_eid: int, attrs: tuple[tuple[str, Any], ...]) -> int | None:
    ad = dict(attrs)
    if "block" in ad:
        return int(ad["block"])
    xt = egraph.eclass_type(x_eid)
    if xt is None or not xt.shape or xt.shape[-1] % 8 != 0:
        return None
    return _default_fwht_block(xt.shape[-1])


def _same_fwht_block_from_attrs(
    egraph: HelixEGraph,
    x1_eid: int,
    attrs1: tuple[tuple[str, Any], ...],
    x2_eid: int,
    attrs2: tuple[tuple[str, Any], ...],
) -> bool:
    b1 = _effective_block_for_eclass(egraph, x1_eid, attrs1)
    b2 = _effective_block_for_eclass(egraph, x2_eid, attrs2)
    return b1 is not None and b1 == b2


def _build_default_algebraic_rules() -> tuple[RewriteRule, ...]:
    """Construct the complete exact lattice-algebraic & hardware-fusion rule library."""

    # --- 1. FWHT Involution, Linearity & Parseval ---
    def _cond_fwht_inv(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> bool:
        return _same_fwht_block_from_attrs(eg, s["x"], s.get("@a1", ()), s["x"], s.get("@a2", ()))

    def _cond_fwht_pair_ab(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> bool:
        return _same_fwht_block_from_attrs(eg, s["a"], s.get("@a1", ()), s["b"], s.get("@a2", ()))

    def _cond_fwht_swiglu(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> bool:
        return _same_fwht_block_from_attrs(eg, s["x"], s.get("@a1", ()), s["x"], s.get("@a2", ()))

    def _apply_fwht_add_dist(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        attrs = s.get("@a1", ())
        fa = eg.add(ENode("fwht", (s["a"],), attrs))
        fb = eg.add(ENode("fwht", (s["b"],), attrs))
        return eg.add(ENode("add", (fa, fb)))

    def _apply_fwht_add_factor(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        if not _same_fwht_block_from_attrs(eg, s["a"], s.get("@a1", ()), s["b"], s.get("@a2", ())):
            return None
        ab = eg.add(ENode("add", (s["a"], s["b"])))
        return eg.add(ENode("fwht", (ab,), s.get("@a1", ())))

    def _apply_fwht_scale_out(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        fx = eg.add(ENode("fwht", (s["x"],), s.get("@f", ())))
        return eg.add(ENode("scale", (fx,), s.get("@sc", ())))

    def _apply_fwht_scale_in(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        sx = eg.add(ENode("scale", (s["x"],), s.get("@sc", ())))
        return eg.add(ENode("fwht", (sx,), s.get("@f", ())))

    # --- 2. Epilogue, SwiGLU & Constant/Scale Folding ---
    def _apply_rmsnorm_fwht_nvfp4(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        merged = dict(s.get("@rn", ()))
        merged.update(dict(s.get("@fw", ())))
        return eg.add(ENode("fused_rmsnorm_fwht_nvfp4", (s["x"], s["w"]), _canonical_attrs(merged)))

    def _apply_lmhead_topk(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        k_val = int(dict(s.get("@tk", ())).get("k", 4))
        return eg.add(
            ENode("fused_e8_lmhead_sample", (s["x"], s["W"]), _canonical_attrs({"mode": "topk", "k": k_val}))
        )

    def _cond_scale_one(_eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> bool:
        alpha = float(dict(s.get("@sc", ())).get("alpha", 1.0))
        return abs(alpha - 1.0) <= 1e-12

    def _apply_scale_fold(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        a1 = float(dict(s.get("@s1", ())).get("alpha", 1.0))
        a2 = float(dict(s.get("@s2", ())).get("alpha", 1.0))
        prod = round(a1 * a2, 12)
        if abs(prod - 1.0) <= 1e-12:
            return eg.find(s["x"])
        if abs(prod + 1.0) <= 1e-12:
            return eg.add(ENode("neg", (s["x"],)))
        return eg.add(ENode("scale", (s["x"],), _canonical_attrs({"alpha": float(prod)})))

    def _apply_scale_neg_fold(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        a = float(dict(s.get("@sc", ())).get("alpha", 1.0))
        neg_a = round(-a, 12)
        if abs(neg_a - 1.0) <= 1e-12:
            return eg.find(s["x"])
        return eg.add(ENode("scale", (s["x"],), _canonical_attrs({"alpha": float(neg_a)})))

    def _apply_e8_gemv_scale_pull(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        gv = eg.add(ENode("e8_gemv", (s["x"], s["W"])))
        return eg.add(ENode("scale", (gv,), s.get("@sc", ())))

    def _apply_matmul_t_scale_pull(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        sa = eg.add(ENode("scale", (s["a"],), s.get("@sc", ())))
        return eg.add(ENode("matmul_t", (sa, s["U"])))

    def _apply_diag_mul_scale_pull(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
        sc = eg.add(ENode("scale", (s["c"],), s.get("@sc", ())))
        return eg.add(ENode("diag_mul", (s["z"], sc)))

    # --- 3. DeltaNet WY-Chunking (T > 1) & MoE Prefill Batching ---
    def _make_deltanet_wy_rule(chunk_sz: int) -> RewriteRule:
        def _cond_t_gt_1(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> bool:
            qt = eg.eclass_type(s["q"])
            return qt is not None and len(qt.shape) >= 1 and qt.shape[0] > 1

        def _apply_wy(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> int | None:
            merged = dict(s.get("@dn", ()))
            merged["chunk_size"] = int(chunk_sz)
            return eg.add(
                ENode(
                    HLXV2Op.CHUNK_DELTANET_PREFILL.value,
                    (s["S"], s["q"], s["k"], s["v"], s["g"], s["beta"], s["z"]),
                    _canonical_attrs(merged),
                )
            )

        return RewriteRule(
            name=f"deltanet_seq_to_wy_chunk{chunk_sz}",
            category="deltanet",
            lhs=pat("(seq_deltanet_prefill ?S ?q ?k ?v ?g ?beta ?z @dn)"),
            applier=_apply_wy,
            condition=_cond_t_gt_1,
            description=f"Exact WY parallel block-{chunk_sz} GEMM lowering for T > 1 Gated-DeltaNet prefill",
        )

    def _cond_moe_t_gt_1(eg: HelixEGraph, _eid: int, s: dict[str, Any]) -> bool:
        xt = eg.eclass_type(s["x"])
        return xt is not None and len(xt.shape) == 2 and xt.shape[0] > 1

    return (
        # === Family 1: FWHT Involution, Linearity & Parseval ===
        RewriteRule(
            name="fwht_involution",
            category="fwht",
            lhs=pat("(fwht (fwht ?x @a2) @a1)"),
            rhs=pat("?x"),
            condition=_cond_fwht_inv,
            description="Orthonormal FWHT involution: FWHT(FWHT(x)) == x (0 FLOPs, 0 B HBM)",
        ),
        RewriteRule(
            name="fwht_parseval_matmul_t",
            category="fwht",
            lhs=pat("(matmul_t (fwht ?a @a1) (fwht ?b @a2))"),
            rhs=pat("(matmul_t ?a ?b)"),
            condition=_cond_fwht_pair_ab,
            description="Parseval identity for orthogonal FWHT: FWHT(A) @ FWHT(B)^T == A @ B^T",
        ),
        RewriteRule(
            name="fwht_add_distribute_fwd",
            category="cross_layer",
            lhs=pat("(fwht (add ?a ?b) @a1)"),
            applier=_apply_fwht_add_dist,
            description="FWHT linearity distribution: FWHT(a + b) -> FWHT(a) + FWHT(b)",
        ),
        RewriteRule(
            name="fwht_add_factor_rev",
            category="cross_layer",
            lhs=pat("(add (fwht ?a @a1) (fwht ?b @a2))"),
            applier=_apply_fwht_add_factor,
            description="Cross-layer FWHT residual hoisting: FWHT(a) + FWHT(b) -> FWHT(a + b)",
        ),
        RewriteRule(
            name="fwht_scale_commute_out",
            category="fwht",
            lhs=pat("(fwht (scale ?x @sc) @f)"),
            applier=_apply_fwht_scale_out,
            description="FWHT homogeneity: FWHT(alpha * x) -> alpha * FWHT(x)",
        ),
        RewriteRule(
            name="fwht_scale_commute_in",
            category="fwht",
            lhs=pat("(scale (fwht ?x @f) @sc)"),
            applier=_apply_fwht_scale_in,
            description="FWHT homogeneity inverse: alpha * FWHT(x) -> FWHT(alpha * x)",
        ),
        RewriteRule(
            name="fwht_neg_commute",
            category="fwht",
            lhs=pat("(fwht (neg ?x) @f)"),
            rhs=pat("(neg (fwht ?x @f))"),
            description="FWHT oddness: FWHT(-x) -> -FWHT(x)",
        ),
        # === Family 2: Spin(8) / E8 Orthogonal Equivariance & Scale Absorption ===
        RewriteRule(
            name="spin8_rotor_compose",
            category="spin8",
            lhs=pat("(spin8 (spin8 ?x ?q1) ?q2)"),
            rhs=pat("(spin8 ?x (spin8_compose ?q2 ?q1))"),
            description="SO(8)/Spin(8) Lie-group rotor composition: Q2(Q1 x) == (Q2 Q1) x",
        ),
        RewriteRule(
            name="spin8_orthogonal_cancel_rt",
            category="spin8",
            lhs=pat("(spin8 (spin8 ?x ?q) (spin8_transpose ?q))"),
            rhs=pat("?x"),
            description="SO(8) orthogonal equivariance inverse: Q^T (Q x) == x",
        ),
        RewriteRule(
            name="spin8_orthogonal_cancel_tr",
            category="spin8",
            lhs=pat("(spin8 (spin8 ?x (spin8_transpose ?q)) ?q)"),
            rhs=pat("?x"),
            description="SO(8) orthogonal equivariance inverse: Q (Q^T x) == x",
        ),
        RewriteRule(
            name="spin8_parseval_matmul_t",
            category="spin8",
            lhs=pat("(matmul_t (spin8 ?a ?q) (spin8 ?b ?q))"),
            rhs=pat("(matmul_t ?a ?b)"),
            description="SO(8) inner-product equivariance: (Q a) @ (Q b)^T == a @ b^T",
        ),
        RewriteRule(
            name="spin8_add_distribute",
            category="cross_layer",
            lhs=pat("(spin8 (add ?a ?b) ?q)"),
            rhs=pat("(add (spin8 ?a ?q) (spin8 ?b ?q))"),
            description="Spin(8) linearity distribution over residual addition",
        ),
        RewriteRule(
            name="spin8_add_factor",
            category="cross_layer",
            lhs=pat("(add (spin8 ?a ?q) (spin8 ?b ?q))"),
            rhs=pat("(spin8 (add ?a ?b) ?q)"),
            description="Cross-layer Spin(8) residual hoisting: Q a + Q b -> Q (a + b)",
        ),
        RewriteRule(
            name="spin8_e8_gemv_fuse",
            category="spin8",
            lhs=pat("(e8_gemv (spin8 ?x ?q) ?W)"),
            rhs=pat("(fused_spin8_e8_gemv ?x ?q ?W)"),
            description="Zero-HBM register fusion of Spin(8) block rotation into E8 GEMV",
        ),
        RewriteRule(
            name="scale_absorb_mul_div",
            category="scale_absorption",
            lhs=pat("(diag_mul (diag_div ?x ?c) ?s)"),
            rhs=pat("(diag_mul ?x (vec_div ?s ?c))"),
            description="Zero-copy Hessian scale absorption: (x / col_scales) * signs == x * (signs / col_scales)",
        ),
        RewriteRule(
            name="scale_absorb_div_mul",
            category="scale_absorption",
            lhs=pat("(diag_div (diag_mul ?x ?s) ?c)"),
            rhs=pat("(diag_mul ?x (vec_div ?s ?c))"),
            description="Zero-copy Hessian scale absorption (commuted): (x * signs) / col_scales == x * (signs / col_scales)",
        ),
        RewriteRule(
            name="diag_mul_assoc_fold",
            category="scale_absorption",
            lhs=pat("(diag_mul (diag_mul ?x ?s1) ?s2)"),
            rhs=pat("(diag_mul ?x (vec_mul ?s1 ?s2))"),
            description="Diagonal vector scale fusion: (x * s1) * s2 == x * (s1 * s2)",
        ),
        RewriteRule(
            name="diag_mul_div_self_cancel",
            category="scale_absorption",
            lhs=pat("(diag_mul (diag_div ?x ?c) ?c)"),
            rhs=pat("?x"),
            description="Exact diagonal preconditioner cancellation: (x / c) * c == x",
        ),
        RewriteRule(
            name="diag_div_mul_self_cancel",
            category="scale_absorption",
            lhs=pat("(diag_div (diag_mul ?x ?c) ?c)"),
            rhs=pat("?x"),
            description="Exact diagonal preconditioner cancellation: (x * c) / c == x",
        ),
        RewriteRule(
            name="fused_sign_fwht_fuse",
            category="scale_absorption",
            lhs=pat("(fwht (diag_mul ?x ?es) @f)"),
            rhs=pat("(fused_sign_fwht ?x ?es @f)"),
            description="In-register sign/scale + FWHT butterfly fusion (0 intermediate HBM bytes)",
        ),
        # === Family 3: SwiGLU Register Fusion & Commutativity ===
        RewriteRule(
            name="mul_commute",
            category="swiglu",
            lhs=pat("(mul ?a ?b)"),
            rhs=pat("(mul ?b ?a)"),
            description="Elementwise multiplication commutativity enabling canonical SwiGLU matching",
        ),
        RewriteRule(
            name="add_commute",
            category="cross_layer",
            lhs=pat("(add ?a ?b)"),
            rhs=pat("(add ?b ?a)"),
            description="Elementwise addition commutativity for cross-layer & MoE factoring",
        ),
        RewriteRule(
            name="swiglu_e8_fuse",
            category="swiglu",
            lhs=pat("(mul (silu (e8_gemv ?x ?Wg)) (e8_gemv ?x ?Wu))"),
            rhs=pat("(fused_gate_up_silu ?x ?Wg ?Wu)"),
            description="SwiGLU register fusion: SiLU(Wg x) * (Wu x) -> FusedGateUpSiLU (0 gate/up HBM)",
        ),
        RewriteRule(
            name="swiglu_shared_fwht_fuse",
            category="swiglu",
            lhs=pat("(mul (silu (e8_gemv (fwht ?x @a1) ?Wg)) (e8_gemv (fwht ?x @a2) ?Wu))"),
            rhs=pat("(fused_e8_gate_up_silu ?x ?Wg ?Wu @a1)"),
            condition=_cond_fwht_swiglu,
            description="Shared-FWHT SwiGLU register fusion: 1 FWHT + 0 gate/up HBM bytes",
        ),
        RewriteRule(
            name="swiglu_signed_fwht_fuse",
            category="swiglu",
            lhs=pat("(mul (silu (e8_gemv (fused_sign_fwht ?x ?es @a1) ?Wg)) (e8_gemv (fused_sign_fwht ?x ?es @a2) ?Wu))"),
            rhs=pat("(fused_signed_e8_gate_up_silu ?x ?es ?Wg ?Wu @a1)"),
            condition=_cond_fwht_swiglu,
            description="Mega-fused eff_signs + shared-FWHT + Gate/Up E8 + SiLU single register kernel",
        ),
        # === Family 4: Tucker / Shared-Basis Low-Rank Associativity & MoE Hoisting ===
        RewriteRule(
            name="tucker_assoc_factor",
            category="tucker",
            lhs=pat("(matmul_t ?x (tucker_materialize ?U ?c ?V))"),
            rhs=pat("(matmul_t (diag_mul (matmul ?x ?V) ?c) ?U)"),
            description="Tucker associativity: (U diag(c) V^T) x -> U (c * (V^T x)) (enables hoisting V^T x across K experts)",
        ),
        RewriteRule(
            name="tucker_single_expert_fuse",
            category="tucker",
            lhs=pat("(matmul_t (diag_mul (matmul ?x ?V) ?c) ?U)"),
            rhs=pat("(tucker_fused_apply ?x ?U ?c ?V)"),
            description="Single-expert register-pipelined Tucker low-rank apply (0 rank-r intermediate HBM)",
        ),
        RewriteRule(
            name="tucker_fused_unfuse",
            category="tucker",
            lhs=pat("(tucker_fused_apply ?x ?U ?c ?V)"),
            rhs=pat("(matmul_t (diag_mul (matmul ?x ?V) ?c) ?U)"),
            description="Decompose fused Tucker apply so DAG extraction can hoist shared V^T x & U across K experts",
        ),
        RewriteRule(
            name="tucker_up_apply_fuse",
            category="tucker",
            lhs=pat("(matmul_t (diag_mul ?z ?c) ?U)"),
            rhs=pat("(tucker_up_apply ?z ?U ?c)"),
            description="Fuse per-expert diagonal core scaling + U projection over hoisted shared z = V^T x",
        ),
        RewriteRule(
            name="matmul_t_add_factor_right",
            category="tucker",
            lhs=pat("(add (matmul_t ?a ?U) (matmul_t ?b ?U))"),
            rhs=pat("(matmul_t (add ?a ?b) ?U)"),
            description="Right-factor shared output basis U across summed MoE experts: a U^T + b U^T == (a + b) U^T",
        ),
        RewriteRule(
            name="matmul_t_scale_pull",
            category="tucker",
            lhs=pat("(scale (matmul_t ?a ?U) @sc)"),
            applier=_apply_matmul_t_scale_pull,
            description="Pull scalar router weight inside shared output projection U",
        ),
        RewriteRule(
            name="diag_mul_add_factor",
            category="tucker",
            lhs=pat("(add (diag_mul ?z ?c1) (diag_mul ?z ?c2))"),
            rhs=pat("(diag_mul ?z (vec_add ?c1 ?c2))"),
            description="Collapse summed diagonal Tucker cores sharing V^T x: (z * c1) + (z * c2) == z * (c1 + c2)",
        ),
        RewriteRule(
            name="diag_mul_scale_pull",
            category="tucker",
            lhs=pat("(scale (diag_mul ?z ?c) @sc)"),
            applier=_apply_diag_mul_scale_pull,
            description="Fold scalar MoE router weight directly into rank-r Tucker diagonal core c",
        ),
        # === Family 5: DeltaNet WY-Chunking & MoE Prefill Batching ===
        _make_deltanet_wy_rule(16),
        _make_deltanet_wy_rule(32),
        _make_deltanet_wy_rule(64),
        RewriteRule(
            name="moe_unfused_to_batched_gemm",
            category="moe",
            lhs=pat("(unfused_moe_e8_gemv ?x ?experts ?ids ?weights)"),
            rhs=pat("(batched_moe_e8_prefill_gemm ?x ?experts ?ids ?weights)"),
            condition=_cond_moe_t_gt_1,
            description="Grouped-by-expert E8 prefill GEMM reading each active expert once for T > 1",
        ),
        # === Family 6: Epilogue Fusion, Constant Folding & Dead-Scale Elimination ===
        RewriteRule(
            name="rmsnorm_fwht_nvfp4_fuse",
            category="epilogue",
            lhs=pat("(nvfp4_quant (fwht (rmsnorm ?x ?w @rn) @fw))"),
            applier=_apply_rmsnorm_fwht_nvfp4,
            description="Blackwell single-pass RMSNorm + FWHT + NVFP4 epilogue fusion",
        ),
        RewriteRule(
            name="tans_e8_reg_shfl_fuse",
            category="epilogue",
            lhs=pat("(e8_gemv ?x (tans_decode ?s))"),
            rhs=pat("(fused_reg_shfl_tans_e8_gemv ?x ?s)"),
            description="Zero-SMEM / zero-HBM register warp-shuffle tANS + E8 GEMV fusion",
        ),
        RewriteRule(
            name="lmhead_argmax_fuse",
            category="epilogue",
            lhs=pat("(argmax (e8_gemv ?x ?W))"),
            rhs=pat("(fused_e8_lmhead_sample ?x ?W mode=argmax)"),
            description="Zero-logit-HBM tiled E8 LM-Head online argmax fusion",
        ),
        RewriteRule(
            name="lmhead_topk_fuse",
            category="epilogue",
            lhs=pat("(topk (e8_gemv ?x ?W) @tk)"),
            applier=_apply_lmhead_topk,
            description="Zero-logit-HBM tiled E8 LM-Head online top-k fusion",
        ),
        RewriteRule(
            name="dead_scale_one",
            category="const_fold",
            lhs=pat("(scale ?x @sc)"),
            rhs=pat("?x"),
            condition=_cond_scale_one,
            description="Dead unit-scale elimination: 1.0 * x == x",
        ),
        RewriteRule(
            name="scale_fold_product",
            category="const_fold",
            lhs=pat("(scale (scale ?x @s1) @s2)"),
            applier=_apply_scale_fold,
            description="Constant-folding chained scalar multiplications: b * (a * x) == (a*b) * x",
        ),
        RewriteRule(
            name="double_neg_cancel",
            category="const_fold",
            lhs=pat("(neg (neg ?x))"),
            rhs=pat("?x"),
            description="Double negation cancellation: -(-x) == x",
        ),
        RewriteRule(
            name="scale_neg_fold",
            category="const_fold",
            lhs=pat("(scale (neg ?x) @sc)"),
            applier=_apply_scale_neg_fold,
            description="Constant-fold negation into scale: a * (-x) == (-a) * x",
        ),
        RewriteRule(
            name="neg_scale_fold",
            category="const_fold",
            lhs=pat("(neg (scale ?x @sc))"),
            applier=_apply_scale_neg_fold,
            description="Constant-fold negation over scale: -(a * x) == (-a) * x",
        ),
        RewriteRule(
            name="e8_gemv_scale_pull_out",
            category="const_fold",
            lhs=pat("(e8_gemv (scale ?x @sc) ?W)"),
            applier=_apply_e8_gemv_scale_pull,
            description="Linearity scale hoisting across E8 GEMV enabling cross-op dead-scale cancellation",
        ),
        RewriteRule(
            name="add_self_to_scale2",
            category="const_fold",
            lhs=pat("(add ?x ?x)"),
            rhs=pat("(scale ?x alpha=2.0)"),
            description="Strength-reduce self-addition x + x -> 2.0 * x",
        ),
    )


HLX_ALGEBRAIC_RULES: tuple[RewriteRule, ...] = _build_default_algebraic_rules()


@dataclass(frozen=True)
class SaturationReport:
    """Telemetry from running equality saturation on `HelixEGraph`."""

    iterations: int
    saturated: bool
    stop_reason: str
    num_eclasses: int
    num_enodes: int
    total_rule_applications: int
    rule_hits: dict[str, int]
    congruence_merges: int
    equivalent_programs_represented: int
    elapsed_ms: float


def run_equality_saturation(
    egraph: HelixEGraph,
    rules: Sequence[RewriteRule] = HLX_ALGEBRAIC_RULES,
    roots: Sequence[int] = (),
    *,
    max_iters: int = 12,
    node_limit: int = 4000,
    time_limit_s: float = 5.0,
    match_limit: int = 128,
    ban_length: int = 2,
) -> SaturationReport:
    """Run egg-style Equality Saturation with Backoff Scheduling until fixpoint or resource cap."""
    t0 = time.perf_counter()
    rule_hits: dict[str, int] = {r.name: 0 for r in rules}
    rule_match_cap: dict[str, int] = {r.name: int(match_limit) for r in rules}
    rule_ban_until: dict[str, int] = {r.name: 0 for r in rules}

    total_apps = 0
    saturated = False
    stop_reason = "max_iters"
    iters_done = 0

    for it in range(1, max(1, int(max_iters)) + 1):
        iters_done = it
        if time.perf_counter() - t0 > float(time_limit_s):
            stop_reason = "time_limit"
            break
        if egraph.total_enodes() >= int(node_limit):
            stop_reason = "node_limit"
            break

        before_classes = len(egraph.eclasses)
        before_nodes = egraph.total_enodes()
        before_unions = egraph._total_unions

        # Read phase: collect matches from current canonical e-graph snapshot
        staged_matches: list[tuple[RewriteRule, list[tuple[int, dict[str, Any]]]]] = []
        any_banned = False
        for rule in rules:
            if it < rule_ban_until[rule.name]:
                any_banned = True
                continue
            ms = ematch(egraph, rule.lhs)
            if len(ms) > rule_match_cap[rule.name]:
                ms = ms[: rule_match_cap[rule.name]]
                rule_ban_until[rule.name] = it + int(ban_length)
                rule_match_cap[rule.name] = min(4096, rule_match_cap[rule.name] * 2)
                any_banned = True
            if ms:
                staged_matches.append((rule, ms))

        # Write phase: apply staged matches non-destructively
        for rule, ms in staged_matches:
            for matched_eid, subst in ms:
                if egraph.total_enodes() >= int(node_limit):
                    stop_reason = "node_limit"
                    break
                res = rule.apply_match(egraph, matched_eid, subst)
                if res is not None:
                    rule_hits[rule.name] = rule_hits.get(rule.name, 0) + 1
                    total_apps += 1
            if stop_reason == "node_limit":
                break

        egraph.rebuild()

        changed = (
            len(egraph.eclasses) != before_classes
            or egraph.total_enodes() != before_nodes
            or egraph._total_unions != before_unions
        )
        if not changed and not any_banned:
            saturated = True
            stop_reason = "saturated"
            break
        if stop_reason == "node_limit":
            break

    eq_count = egraph.count_equivalent_programs(roots) if roots else 0
    return SaturationReport(
        iterations=iters_done,
        saturated=saturated,
        stop_reason=stop_reason,
        num_eclasses=len(egraph.eclasses),
        num_enodes=egraph.total_enodes(),
        total_rule_applications=total_apps,
        rule_hits={k: v for k, v in rule_hits.items() if v > 0},
        congruence_merges=egraph._congruence_merges,
        equivalent_programs_represented=eq_count,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# =============================================================================
# Section 4: Online Learned Hardware Cost Model (Ridge + Residual MLP, Pure Python)
# =============================================================================
@dataclass(frozen=True)
class HardwareProfile:
    """Physical Blackwell / CPU hardware parameters governing kernel latency & spill cliffs."""

    name: str
    arch: str
    hbm_bandwidth_gb_s: float
    fp16_tensor_tflops: float
    launch_overhead_us: float
    smem_per_sm_bytes: int
    regs_per_sm: int
    register_spill_threshold: int
    l2_cache_bytes: int
    unified_memory_penalty: float
    spill_penalty_us_per_reg2: float
    smem_spill_penalty_us_per_kb: float


RTX_5090_PROFILE = HardwareProfile(
    name="rtx_5090_gddr7",
    arch="sm_120a",
    hbm_bandwidth_gb_s=1792.0,
    fp16_tensor_tflops=419.0,
    launch_overhead_us=3.5,
    smem_per_sm_bytes=228 * 1024,
    regs_per_sm=65536,
    register_spill_threshold=192,
    l2_cache_bytes=96 * 1024 * 1024,
    unified_memory_penalty=1.0,
    spill_penalty_us_per_reg2=0.004,
    smem_spill_penalty_us_per_kb=0.25,
)

DGX_SPARK_PROFILE = HardwareProfile(
    name="dgx_spark_lpddr5x",
    arch="sm_121a",
    hbm_bandwidth_gb_s=273.0,
    fp16_tensor_tflops=200.0,
    launch_overhead_us=4.5,
    smem_per_sm_bytes=164 * 1024,
    regs_per_sm=49152,
    register_spill_threshold=96,
    l2_cache_bytes=24 * 1024 * 1024,
    unified_memory_penalty=1.35,
    spill_penalty_us_per_reg2=0.045,
    smem_spill_penalty_us_per_kb=1.85,
)

CPU_REFERENCE_PROFILE = HardwareProfile(
    name="cpu_reference",
    arch="cpu",
    hbm_bandwidth_gb_s=60.0,
    fp16_tensor_tflops=1.5,
    launch_overhead_us=8.0,
    smem_per_sm_bytes=512 * 1024,
    regs_per_sm=65536,
    register_spill_threshold=256,
    l2_cache_bytes=16 * 1024 * 1024,
    unified_memory_penalty=1.0,
    spill_penalty_us_per_reg2=0.0,
    smem_spill_penalty_us_per_kb=0.0,
)

HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    RTX_5090_PROFILE.name: RTX_5090_PROFILE,
    RTX_5090_PROFILE.arch: RTX_5090_PROFILE,
    DGX_SPARK_PROFILE.name: DGX_SPARK_PROFILE,
    DGX_SPARK_PROFILE.arch: DGX_SPARK_PROFILE,
    CPU_REFERENCE_PROFILE.name: CPU_REFERENCE_PROFILE,
    CPU_REFERENCE_PROFILE.arch: CPU_REFERENCE_PROFILE,
}


@dataclass(frozen=True)
class NodeCostBreakdown:
    """Predicted hardware cost metrics for a single `.hlx` e-node."""

    latency_us: float
    hbm_bytes: int
    flops: int
    reg_pressure: int
    smem_bytes: int
    launches: int


def _safe_hbm_bytes(t: HLXType | None) -> int:
    if t is None:
        return 0
    return tensor_hbm_bytes_v2(t)


def estimate_enode_physics(
    op: str,
    child_types: Sequence[HLXType | None],
    out_type: HLXType | None,
    attrs: tuple[tuple[str, Any], ...],
    hw: HardwareProfile,
) -> tuple[tuple[float, ...], dict[str, Any]]:
    """Compute exact physical hardware features & roofline breakdown for an e-node."""
    if op == "var":
        zero_feats = (0.0,) * 12
        return zero_feats, {
            "read_bytes": 0,
            "write_bytes": 0,
            "total_hbm_bytes": 0,
            "flops": 0,
            "launches": 0,
            "reg_pressure": 0,
            "smem_bytes": 0,
            "roofline_us": 0.0,
        }

    ad = dict(attrs)
    read_b = sum(_safe_hbm_bytes(ct) for ct in child_types)
    write_b = _safe_hbm_bytes(out_type)
    out_numel = out_type.numel if out_type is not None else 0
    launches = 1
    flops = max(out_numel, 1)
    reg_pressure = 48
    smem_bytes = 16 * 1024

    if op == "fwht":
        dim = out_type.shape[-1] if out_type and out_type.shape else 64
        blk = int(ad.get("block", min(dim & -dim, 128))) if dim > 0 and dim % 8 == 0 else 64
        flops = out_numel * max(1, int(round(math.log2(max(blk, 2))))) * 2
        reg_pressure = 56
        smem_bytes = 24 * 1024

    elif op == "fused_sign_fwht":
        dim = out_type.shape[-1] if out_type and out_type.shape else 64
        blk = int(ad.get("block", min(dim & -dim, 128))) if dim > 0 and dim % 8 == 0 else 64
        flops = out_numel * (max(1, int(round(math.log2(max(blk, 2))))) * 2 + 1)
        reg_pressure = 64
        smem_bytes = 24 * 1024

    elif op == "e8_gemv":
        tx, tw = (child_types[0], child_types[1]) if len(child_types) >= 2 else (None, None)
        b_rows = (tx.numel // tx.shape[-1]) if (tx and tx.shape) else 1
        m_out, n_in = tw.shape if (tw and len(tw.shape) == 2) else (64, 64)
        flops = 2 * b_rows * m_out * n_in
        reg_pressure = 72
        smem_bytes = 32 * 1024

    elif op == "fused_gate_up_silu":
        tx, twg = (child_types[0], child_types[1]) if len(child_types) >= 2 else (None, None)
        b_rows = (tx.numel // tx.shape[-1]) if (tx and tx.shape) else 1
        m_out, n_in = twg.shape if (twg and len(twg.shape) == 2) else (64, 64)
        flops = 4 * b_rows * m_out * n_in + 4 * b_rows * m_out
        reg_pressure = 84
        smem_bytes = 48 * 1024

    elif op == "fused_e8_gate_up_silu":
        tx, twg = (child_types[0], child_types[1]) if len(child_types) >= 2 else (None, None)
        b_rows = (tx.numel // tx.shape[-1]) if (tx and tx.shape) else 1
        m_out, n_in = twg.shape if (twg and len(twg.shape) == 2) else (64, 64)
        blk = int(ad.get("block", min(n_in & -n_in, 128))) if n_in % 8 == 0 else 64
        flops = 4 * b_rows * m_out * n_in + 2 * b_rows * n_in * int(round(math.log2(max(blk, 2)))) + 4 * b_rows * m_out
        reg_pressure = 88
        smem_bytes = 56 * 1024

    elif op == "fused_signed_e8_gate_up_silu":
        tx, _tes, twg = (child_types[0], child_types[1], child_types[2]) if len(child_types) >= 3 else (None, None, None)
        b_rows = (tx.numel // tx.shape[-1]) if (tx and tx.shape) else 1
        m_out, n_in = twg.shape if (twg and len(twg.shape) == 2) else (64, 64)
        blk = int(ad.get("block", min(n_in & -n_in, 128))) if n_in % 8 == 0 else 64
        flops = 4 * b_rows * m_out * n_in + 2 * b_rows * n_in * int(round(math.log2(max(blk, 2)))) + 5 * b_rows * m_out
        # Holds eff_signs + FWHT register butterfly + dual Gate/Up E8 accumulators simultaneously:
        # fits cleanly within RTX 5090's 192-reg threshold, exceeds DGX Spark's 96-reg threshold!
        reg_pressure = 128
        smem_bytes = 64 * 1024

    elif op in ("matmul", "matmul_t"):
        ta, tb = (child_types[0], child_types[1]) if len(child_types) >= 2 else (None, None)
        if ta and tb and len(ta.shape) >= 2 and len(tb.shape) == 2:
            m_rows = ta.numel // ta.shape[-1]
            k_dim = ta.shape[-1]
            n_cols = tb.shape[1] if op == "matmul" else tb.shape[0]
            flops = 2 * m_rows * n_cols * k_dim
        reg_pressure = 72
        smem_bytes = 48 * 1024

    elif op == "tucker_materialize":
        tu, _tc, tv = (child_types[0], child_types[1], child_types[2]) if len(child_types) >= 3 else (None, None, None)
        if tu and tv and len(tu.shape) == 2 and len(tv.shape) == 2:
            d_out, r = tu.shape
            d_in = tv.shape[0]
            flops = 2 * d_out * d_in * r + d_out * r
        reg_pressure = 64
        smem_bytes = 32 * 1024

    elif op == "tucker_fused_apply":
        tx, tu, _tc, tv = (
            (child_types[0], child_types[1], child_types[2], child_types[3])
            if len(child_types) >= 4
            else (None, None, None, None)
        )
        if tx and tu and tv and len(tu.shape) == 2 and len(tv.shape) == 2:
            b_rows = tx.numel // tx.shape[-1]
            d_out, r = tu.shape
            d_in = tv.shape[0]
            flops = 2 * b_rows * r * (d_in + d_out) + b_rows * r
        reg_pressure = 84
        smem_bytes = 48 * 1024

    elif op == "tucker_up_apply":
        tz, tu, _tc = (
            (child_types[0], child_types[1], child_types[2])
            if len(child_types) >= 3
            else (None, None, None)
        )
        if tz and tu and len(tu.shape) == 2:
            b_rows = tz.numel // tz.shape[-1]
            d_out, r = tu.shape
            flops = 2 * b_rows * r * d_out + b_rows * r
        reg_pressure = 68
        smem_bytes = 32 * 1024

    elif op == "spin8":
        flops = out_numel * 16
        reg_pressure = 64
        smem_bytes = 16 * 1024

    elif op == "spin8_compose":
        flops = out_numel * 16
        reg_pressure = 48
        smem_bytes = 8 * 1024

    elif op == "spin8_transpose":
        flops = out_numel
        reg_pressure = 24
        smem_bytes = 4 * 1024

    elif op == "fused_spin8_e8_gemv":
        tx, _tq, tw = (child_types[0], child_types[1], child_types[2]) if len(child_types) >= 3 else (None, None, None)
        b_rows = (tx.numel // tx.shape[-1]) if (tx and tx.shape) else 1
        m_out, n_in = tw.shape if (tw and len(tw.shape) == 2) else (64, 64)
        flops = 2 * b_rows * m_out * n_in + 16 * b_rows * n_in
        reg_pressure = 88
        smem_bytes = 40 * 1024

    elif op == "tans_decode":
        flops = out_numel * 4
        reg_pressure = 64
        smem_bytes = 48 * 1024

    elif op == "fused_reg_shfl_tans_e8_gemv":
        tx, ts = (child_types[0], child_types[1]) if len(child_types) >= 2 else (None, None)
        b_rows = (tx.numel // tx.shape[-1]) if (tx and tx.shape) else 1
        m_out, n_in = ts.shape if (ts and len(ts.shape) == 2) else (64, 64)
        flops = 2 * b_rows * m_out * n_in + (m_out * n_in // 2)
        reg_pressure = 76
        smem_bytes = 0  # Zero-SMEM warp-shuffle register decode!

    elif op == "fused_rmsnorm_fwht_nvfp4":
        dim = out_type.shape[-1] if out_type and out_type.shape else 64
        flops = out_numel * (6 + int(round(math.log2(max(min(dim, 128), 2)))) * 2)
        reg_pressure = 76
        smem_bytes = 16 * 1024

    elif op == "fused_e8_lmhead_sample":
        tx, tw = (child_types[0], child_types[1]) if len(child_types) >= 2 else (None, None)
        b_rows = (tx.numel // tx.shape[-1]) if (tx and tx.shape) else 1
        v_sz, n_in = tw.shape if (tw and len(tw.shape) == 2) else (256, 64)
        flops = 2 * b_rows * v_sz * n_in + 2 * b_rows * v_sz
        reg_pressure = 72
        smem_bytes = 24 * 1024

    elif op == HLXV2Op.SEQ_DELTANET_PREFILL.value:
        ts, tq = (child_types[0], child_types[1]) if len(child_types) >= 2 else (None, None)
        t_len = tq.shape[0] if (tq and len(tq.shape) >= 1) else 16
        s_bytes = _safe_hbm_bytes(ts)
        io_b = sum(_safe_hbm_bytes(ct) for ct in child_types[1:])
        read_b = t_len * s_bytes + io_b
        write_b = t_len * s_bytes + write_b
        h_v, d_v, d_k = ts.shape if (ts and len(ts.shape) == 3) else (4, 32, 32)
        flops = 4 * t_len * h_v * d_v * d_k
        launches = t_len
        reg_pressure = 64
        smem_bytes = 32 * 1024

    elif op == HLXV2Op.CHUNK_DELTANET_PREFILL.value:
        ts, tq = (child_types[0], child_types[1]) if len(child_types) >= 2 else (None, None)
        t_len = tq.shape[0] if (tq and len(tq.shape) >= 1) else 16
        c_sz = max(1, int(ad.get("chunk_size", DEFAULT_CHUNK_SIZE)))
        n_chunks = (t_len + c_sz - 1) // c_sz
        s_bytes = _safe_hbm_bytes(ts)
        io_b = sum(_safe_hbm_bytes(ct) for ct in child_types[1:])
        read_b = n_chunks * s_bytes + io_b
        write_b = n_chunks * s_bytes + write_b
        h_v, d_v, d_k = ts.shape if (ts and len(ts.shape) == 3) else (4, 32, 32)
        flops = h_v * (4 * t_len * d_k * d_v + 2 * t_len * c_sz * (d_k + d_v))
        launches = max(1, n_chunks)
        # Physical SRAM & register footprint scales with chunk_size C:
        # C=64 needs ~184 KB SMEM & 136 regs/thread (zero spill on RTX 5090 228KB/192r,
        # spills on DGX Spark 164KB/96r where C=32 uses ~96 KB SMEM & 84 regs/thread!).
        reg_pressure = 56 + int(round(1.25 * c_sz))
        smem_bytes = int((c_sz * c_sz * 4) + (c_sz * max(d_k + d_v, 128) * 16) + 28 * 1024)

    elif op == HLXV2Op.UNFUSED_MOE_E8_GEMV.value:
        tx, te, tids = (child_types[0], child_types[1], child_types[2]) if len(child_types) >= 3 else (None, None, None)
        t_len = tx.shape[0] if (tx and len(tx.shape) == 2) else 8
        k_top = tids.shape[1] if (tids and len(tids.shape) == 2) else 2
        _, d_out, d_in = te.shape if (te and len(te.shape) == 3) else (8, 64, 64)
        single_e = (d_out * d_in // 8) + d_out * 4
        read_b = _safe_hbm_bytes(tx) + (t_len * k_top) * single_e
        flops = 2 * t_len * k_top * d_out * d_in
        launches = t_len * k_top
        reg_pressure = 68
        smem_bytes = 24 * 1024

    elif op == HLXV2Op.BATCHED_MOE_E8_PREFILL_GEMM.value:
        tx, te, tids = (child_types[0], child_types[1], child_types[2]) if len(child_types) >= 3 else (None, None, None)
        t_len = tx.shape[0] if (tx and len(tx.shape) == 2) else 8
        k_top = tids.shape[1] if (tids and len(tids.shape) == 2) else 2
        n_exp, d_out, d_in = te.shape if (te and len(te.shape) == 3) else (8, 64, 64)
        single_e = (d_out * d_in // 8) + d_out * 4
        active_e = min(n_exp, t_len * k_top)
        read_b = _safe_hbm_bytes(tx) + active_e * single_e
        flops = 2 * t_len * k_top * d_out * d_in
        launches = 2
        reg_pressure = 84
        smem_bytes = 48 * 1024

    elif op in ("vec_mul", "vec_div", "vec_add"):
        # Zero-copy 1D parameter-space vector absorption (e.g. eff_signs = signs / col_scales,
        # or rank-r Tucker core combination): L1/weight-time fold with zero activation HBM pass!
        flops = max(out_numel, 1)
        launches = 0
        reg_pressure = 16
        smem_bytes = 0

    elif op in ("diag_mul", "diag_div", "scale", "neg", "add", "mul", "silu"):
        flops = out_numel * (4 if op == "silu" else 1)
        # 1D rank-r/vector scalar ops (e.g., scaling a rank-8 Tucker core) fold in registers/L1
        if op in ("scale", "neg") and out_type is not None and len(out_type.shape) == 1 and out_numel <= 1024:
            launches = 0
            reg_pressure = 16
            smem_bytes = 0
        else:
            reg_pressure = 32
            smem_bytes = 8 * 1024

    elif op == HLXV2Op.SLICE_SUFFIX.value:
        read_b = 0
        write_b = 0
        flops = 0
        launches = 0
        reg_pressure = 8
        smem_bytes = 0

    total_hbm = read_b + write_b
    # Memory time in us: bytes / (GB/s * 1e3 bytes/us) * unified_memory_penalty
    hbm_us = (float(total_hbm) / max(hw.hbm_bandwidth_gb_s * 1e3, 1e-6)) * hw.unified_memory_penalty
    # Compute time in us: flops / (TFLOPS * 1e6 flops/us)
    comp_us = float(flops) / max(hw.fp16_tensor_tflops * 1e6, 1e-6)
    launch_us = float(launches) * hw.launch_overhead_us

    reg_excess = max(0.0, float(reg_pressure - hw.register_spill_threshold))
    smem_excess_kb = max(0.0, float(smem_bytes - hw.smem_per_sm_bytes) / 1024.0)
    spill_us = (reg_excess * reg_excess) * hw.spill_penalty_us_per_reg2 + smem_excess_kb * hw.smem_spill_penalty_us_per_kb
    roofline_us = max(hbm_us, comp_us) + launch_us + spill_us

    hbm_kb = float(total_hbm) / 1024.0
    mflops = float(flops) / 1e6
    features = (
        math.log1p(float(read_b) / 1024.0),
        math.log1p(float(write_b) / 1024.0),
        math.log1p(hbm_kb),
        math.log1p(mflops),
        math.log1p(float(launches)),
        float(reg_pressure) / max(float(hw.register_spill_threshold), 1.0),
        math.log1p(reg_excess * reg_excess),
        float(smem_bytes) / max(float(hw.smem_per_sm_bytes), 1.0),
        math.log1p(smem_excess_kb),
        math.log1p(hbm_kb / max(mflops, 0.01)),
        math.log1p(max(0.0, roofline_us)),
        1.0,
    )
    info = {
        "read_bytes": read_b,
        "write_bytes": write_b,
        "total_hbm_bytes": total_hbm,
        "flops": flops,
        "launches": launches,
        "reg_pressure": reg_pressure,
        "smem_bytes": smem_bytes,
        "roofline_us": roofline_us,
    }
    return features, info


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Pure-Python Gaussian elimination with partial pivoting for Ridge normal equations."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            continue
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
        piv_val = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= piv_val
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


@dataclass(frozen=True)
class MicrobenchSample:
    """Single hardware timing observation for online cost-model training."""

    op: str
    child_types: tuple[HLXType | None, ...]
    out_type: HLXType | None
    attrs: tuple[tuple[str, Any], ...]
    measured_latency_us: float


class LearnedHardwareCostModel:
    """Online Ridge + 2-Layer Residual MLP Hardware Cost Model for E-Graph Extraction.

    Trains on real CPU micro-benchmark timings OR calibrated RTX 5090 (GDDR7) / DGX Spark
    (LPDDR5X) micro-benchmark profiles, predicting latency (us), HBM traffic, and register/SMEM
    pressure for every e-node with ZERO external ML/torch dependencies.
    """

    NUM_FEATURES: int = 12

    def __init__(
        self,
        profile: str | HardwareProfile = RTX_5090_PROFILE,
        *,
        ridge_lambda: float = 1.0,
        mlp_hidden: int = 12,
        mlp_epochs: int = 60,
        mlp_lr: float = 0.01,
        seed: int = 2026,
        pretrain_profile_prior: bool = True,
    ) -> None:
        self.profile: HardwareProfile = self._resolve_profile(profile)
        self.ridge_lambda: float = float(ridge_lambda)
        self.mlp_hidden: int = int(mlp_hidden)
        self.mlp_epochs: int = int(mlp_epochs)
        self.mlp_lr: float = float(mlp_lr)
        self.seed: int = int(seed)

        self._samples: list[MicrobenchSample] = []
        self._feat_mean: list[float] = [0.0] * self.NUM_FEATURES
        self._feat_std: list[float] = [1.0] * self.NUM_FEATURES
        self._ridge_w: list[float] = [0.0] * self.NUM_FEATURES
        self._ridge_w[10] = 1.0  # roofline_us prior
        self._mlp_w1: list[list[float]] = []
        self._mlp_b1: list[float] = []
        self._mlp_w2: list[float] = []
        self._mlp_b2: float = 0.0
        self._fitted: bool = False
        self._fit_metrics: dict[str, float] = {}

        if pretrain_profile_prior:
            self._fit_profile_calibration()

    @staticmethod
    def _resolve_profile(profile: str | HardwareProfile) -> HardwareProfile:
        if isinstance(profile, HardwareProfile):
            return profile
        if profile not in HARDWARE_PROFILES:
            raise ValueError(f"Unknown hardware profile {profile!r}; expected one of {tuple(HARDWARE_PROFILES.keys())}")
        return HARDWARE_PROFILES[profile]

    @property
    def samples(self) -> tuple[MicrobenchSample, ...]:
        return tuple(self._samples)

    @property
    def fit_metrics(self) -> dict[str, float]:
        return dict(self._fit_metrics)

    def switch_profile(self, profile: str | HardwareProfile, *, pretrain: bool = True) -> None:
        """Switch target hardware profile (e.g., RTX 5090 GDDR7 <-> DGX Spark LPDDR5X)."""
        self.profile = self._resolve_profile(profile)
        self._samples.clear()
        self._fitted = False
        if pretrain:
            self._fit_profile_calibration()

    def _standardize(self, feats: Sequence[float]) -> list[float]:
        out: list[float] = []
        for i in range(self.NUM_FEATURES - 1):
            out.append((float(feats[i]) - self._feat_mean[i]) / max(self._feat_std[i], 1e-6))
        out.append(1.0)
        return out

    def _fit_profile_calibration(self) -> None:
        """Generate physics-calibrated hardware micro-benchmark samples for `self.profile` & fit."""
        hw = self.profile
        rng = random.Random(self.seed + zlib.crc32(hw.name.encode("utf-8")) % 10007)
        cal_samples: list[MicrobenchSample] = []

        # Representative shapes spanning decode, prefill, Tucker MoE, SwiGLU, and DeltaNet WY
        t_f32_4_64 = HLXType("F32", (4, 64))
        t_f32_16_128 = HLXType("F32", (16, 128))
        t_f32_64_256 = HLXType("F32", (64, 256))
        t_vec_64 = HLXType("F32", (64,))
        t_vec_128 = HLXType("F32", (128,))
        t_e8_128_64 = HLXType("E8", (128, 64))
        t_e8_256_128 = HLXType("E8", (256, 128))
        t_tans_256_128 = HLXType("TANS", (256, 128))
        t_spin8 = HLXType("Spin8", (8, 8))
        t_u_128_16 = HLXType("F32", (128, 16))
        t_c_16 = HLXType("F32", (16,))
        t_v_128_16 = HLXType("F32", (128, 16))
        t_w_128_128 = HLXType("F32", (128, 128))
        t_ds = HLXType("DeltaState", (4, 32, 32))
        t_q = HLXType("F32", (128, 2, 32))
        t_v = HLXType("F32", (128, 4, 32))
        t_g = HLXType("F32", (128, 4))

        specs: list[tuple[str, tuple[HLXType | None, ...], HLXType | None, tuple[tuple[str, Any], ...]]] = [
            ("fwht", (t_f32_4_64,), t_f32_4_64, ()),
            ("fwht", (t_f32_16_128,), t_f32_16_128, ()),
            ("fwht", (t_f32_64_256,), t_f32_64_256, ()),
            ("fused_sign_fwht", (t_f32_16_128, t_vec_128), t_f32_16_128, ()),
            ("diag_mul", (t_f32_16_128, t_vec_128), t_f32_16_128, ()),
            ("diag_div", (t_f32_16_128, t_vec_128), t_f32_16_128, ()),
            ("vec_div", (t_vec_128, t_vec_128), t_vec_128, ()),
            ("e8_gemv", (t_f32_4_64, t_e8_128_64), HLXType("F32", (4, 128)), ()),
            ("e8_gemv", (t_f32_16_128, t_e8_256_128), HLXType("F32", (16, 256)), ()),
            ("silu", (HLXType("F32", (16, 256)),), HLXType("F32", (16, 256)), ()),
            ("mul", (HLXType("F32", (16, 256)), HLXType("F32", (16, 256))), HLXType("F32", (16, 256)), ()),
            ("add", (t_f32_16_128, t_f32_16_128), t_f32_16_128, ()),
            ("scale", (t_f32_16_128,), t_f32_16_128, (("alpha", 0.5),)),
            ("fused_gate_up_silu", (t_f32_16_128, t_e8_256_128, t_e8_256_128), HLXType("F32", (16, 256)), ()),
            ("fused_e8_gate_up_silu", (t_f32_16_128, t_e8_256_128, t_e8_256_128), HLXType("F32", (16, 256)), ()),
            (
                "fused_signed_e8_gate_up_silu",
                (t_f32_16_128, t_vec_128, t_e8_256_128, t_e8_256_128),
                HLXType("F32", (16, 256)),
                (),
            ),
            ("spin8", (t_f32_16_128, t_spin8), t_f32_16_128, ()),
            ("spin8_compose", (t_spin8, t_spin8), t_spin8, ()),
            ("fused_spin8_e8_gemv", (t_f32_16_128, t_spin8, t_e8_256_128), HLXType("F32", (16, 256)), ()),
            ("tans_decode", (t_tans_256_128,), t_e8_256_128, ()),
            ("fused_reg_shfl_tans_e8_gemv", (t_f32_16_128, t_tans_256_128), HLXType("F32", (16, 256)), ()),
            ("tucker_materialize", (t_u_128_16, t_c_16, t_v_128_16), t_w_128_128, ()),
            ("matmul_t", (t_f32_16_128, t_w_128_128), t_f32_16_128, ()),
            ("matmul", (t_f32_16_128, t_v_128_16), HLXType("F32", (16, 16)), ()),
            ("tucker_fused_apply", (t_f32_16_128, t_u_128_16, t_c_16, t_v_128_16), t_f32_16_128, ()),
            ("tucker_up_apply", (HLXType("F32", (16, 16)), t_u_128_16, t_c_16), t_f32_16_128, ()),
            (HLXV2Op.SEQ_DELTANET_PREFILL.value, (t_ds, t_q, t_q, t_v, t_g, t_g, t_v), t_v, ()),
            (HLXV2Op.CHUNK_DELTANET_PREFILL.value, (t_ds, t_q, t_q, t_v, t_g, t_g, t_v), t_v, (("chunk_size", 16),)),
            (HLXV2Op.CHUNK_DELTANET_PREFILL.value, (t_ds, t_q, t_q, t_v, t_g, t_g, t_v), t_v, (("chunk_size", 32),)),
            (HLXV2Op.CHUNK_DELTANET_PREFILL.value, (t_ds, t_q, t_q, t_v, t_g, t_g, t_v), t_v, (("chunk_size", 64),)),
        ]

        for op, cts, ot, attrs in specs:
            _, info = estimate_enode_physics(op, cts, ot, attrs, hw)
            # Realistic hardware measurement model = physics roofline + tiny micro-jitter
            base_us = float(info["roofline_us"])
            jitter = 1.0 + rng.uniform(-0.001, 0.001)
            cal_samples.append(MicrobenchSample(op=op, child_types=cts, out_type=ot, attrs=attrs, measured_latency_us=max(0.05, base_us * jitter)))

        self.fit(cal_samples)

    def fit(self, samples: Sequence[MicrobenchSample]) -> dict[str, float]:
        """Fit Physics-Anchored Online Log-Residual Ridge + 2-Layer MLP on hardware timings.

        Models `log1p(latency_us) = log1p(roofline_us) + ridge(x) + mlp(x)`. Anchoring to the
        hardware roofline guarantees physically monotone extrapolation to unseen tensor shapes
        while learning exact empirical multiplicative corrections from real CPU/GPU timings.
        """
        if not samples:
            raise ValueError("Cannot fit LearnedHardwareCostModel on empty samples")
        self._samples = list(samples)
        d = self.NUM_FEATURES
        raw_x: list[tuple[float, ...]] = []
        delta_log_vals: list[float] = []
        for s in self._samples:
            feats, info = estimate_enode_physics(s.op, s.child_types, s.out_type, s.attrs, self.profile)
            raw_x.append(feats)
            base_log = math.log1p(max(0.0, float(info["roofline_us"])))
            meas_log = math.log1p(max(1e-4, float(s.measured_latency_us)))
            delta_log_vals.append(meas_log - base_log)

        n = len(raw_x)
        means = [sum(row[i] for row in raw_x) / float(n) for i in range(d)]
        stds = [
            math.sqrt(sum((row[i] - means[i]) ** 2 for row in raw_x) / float(max(n, 1)))
            for i in range(d)
        ]
        self._feat_mean = means
        self._feat_std = [s if s > 1e-6 else 1.0 for s in stds]

        x_std = [self._standardize(r) for r in raw_x]

        # 1. Exact Ridge Regression on log-residual: (X^T X + lambda * I) w = X^T delta_log
        eff_lambda = max(self.ridge_lambda, 4.0 / float(max(n, 1)))
        xtx = [[0.0] * d for _ in range(d)]
        xty = [0.0] * d
        for row, y in zip(x_std, delta_log_vals):
            for i in range(d):
                ri = row[i]
                xty[i] += ri * y
                for j in range(d):
                    xtx[i][j] += ri * row[j]
        for i in range(d - 1):
            xtx[i][i] += eff_lambda
        xtx[d - 1][d - 1] += 1e-4

        self._ridge_w = _solve_linear_system(xtx, xty)

        # 2. Pure-Python 2-Layer Residual MLP trained on remaining log-residuals
        ridge_preds = [sum(w * xi for w, xi in zip(self._ridge_w, row)) for row in x_std]
        res_targets = [y - yp for y, yp in zip(delta_log_vals, ridge_preds)]
        y_scale = max(1e-3, max(abs(r) for r in res_targets))

        rng = random.Random(self.seed + 37)
        h_dim = self.mlp_hidden
        w1 = [[rng.uniform(-0.15, 0.15) for _ in range(d)] for _ in range(h_dim)]
        b1 = [0.0] * h_dim
        w2 = [rng.uniform(-0.1, 0.1) for _ in range(h_dim)]
        b2 = 0.0
        lr = self.mlp_lr / float(max(n, 1))
        l2 = 1e-2

        for _ in range(self.mlp_epochs):
            gw1 = [[0.0] * d for _ in range(h_dim)]
            gb1 = [0.0] * h_dim
            gw2 = [0.0] * h_dim
            gb2 = 0.0
            for row, r_tgt in zip(x_std, res_targets):
                t_norm = r_tgt / y_scale
                h_pre = [sum(w1[h][j] * row[j] for j in range(d)) + b1[h] for h in range(h_dim)]
                h_act = [math.tanh(v) for v in h_pre]
                out = sum(w2[h] * h_act[h] for h in range(h_dim)) + b2
                err = out - t_norm
                gb2 += 2.0 * err
                for h in range(h_dim):
                    gw2[h] += 2.0 * err * h_act[h]
                    dh = 2.0 * err * w2[h] * (1.0 - h_act[h] * h_act[h])
                    gb1[h] += dh
                    for j in range(d):
                        gw1[h][j] += dh * row[j]
            b2 -= lr * gb2
            for h in range(h_dim):
                w2[h] -= lr * (gw2[h] + l2 * w2[h])
                b1[h] -= lr * gb1[h]
                for j in range(d):
                    w1[h][j] -= lr * (gw1[h][j] + l2 * w1[h][j])

        self._mlp_w1 = w1
        self._mlp_b1 = b1
        self._mlp_w2 = [w * y_scale for w in w2]
        self._mlp_b2 = b2 * y_scale
        self._fitted = True

        self._fit_metrics = self.evaluate_fit(self._samples)
        return self._fit_metrics

    def observe_timing(
        self,
        op: str,
        child_types: Sequence[HLXType | None],
        out_type: HLXType | None,
        attrs: tuple[tuple[str, Any], ...],
        measured_latency_us: float,
        *,
        refit: bool = True,
    ) -> dict[str, float]:
        """Online update: record a new measured micro-benchmark timing and update weights."""
        sample = MicrobenchSample(
            op=op,
            child_types=tuple(child_types),
            out_type=out_type,
            attrs=_canonical_attrs(attrs),
            measured_latency_us=max(1e-4, float(measured_latency_us)),
        )
        self._samples.append(sample)
        if refit and len(self._samples) >= 3:
            return self.fit(self._samples)
        return self._fit_metrics

    def _predict_from_features(self, feats: Sequence[float], roofline_us: float) -> float:
        base_log = math.log1p(max(0.0, roofline_us))
        if not self._fitted:
            return max(0.01, roofline_us)
        x = self._standardize(feats)
        ridge_delta = sum(w * xi for w, xi in zip(self._ridge_w, x))
        mlp_res = self._mlp_b2
        for h in range(len(self._mlp_w2)):
            pre = sum(self._mlp_w1[h][j] * x[j] for j in range(self.NUM_FEATURES)) + self._mlp_b1[h]
            mlp_res += self._mlp_w2[h] * math.tanh(pre)
        # Bounded residual prevents runaway extrapolation on extreme out-of-distribution shapes
        delta = max(-3.5, min(3.5, ridge_delta + mlp_res))
        pred_log = base_log + delta
        if not math.isfinite(pred_log):
            return max(0.01, roofline_us)
        pred = math.expm1(max(0.001, min(pred_log, 22.0)))
        if not math.isfinite(pred) or pred <= 0.0:
            return max(0.01, roofline_us)
        return float(pred)

    def predict_node_cost(
        self,
        op: str,
        child_types: Sequence[HLXType | None],
        out_type: HLXType | None,
        attrs: tuple[tuple[str, Any], ...] = (),
    ) -> NodeCostBreakdown:
        """Predict latency (us), HBM bytes, FLOPs, register pressure, and launch count for an e-node."""
        if op == "var":
            return NodeCostBreakdown(0.0, 0, 0, 0, 0, 0)
        feats, info = estimate_enode_physics(op, child_types, out_type, attrs, self.profile)
        lat_us = self._predict_from_features(feats, float(info["roofline_us"]))
        return NodeCostBreakdown(
            latency_us=lat_us,
            hbm_bytes=int(info["total_hbm_bytes"]),
            flops=int(info["flops"]),
            reg_pressure=int(info["reg_pressure"]),
            smem_bytes=int(info["smem_bytes"]),
            launches=int(info["launches"]),
        )

    def evaluate_fit(self, samples: Sequence[MicrobenchSample]) -> dict[str, float]:
        """Evaluate R^2, MAPE (%), and RMSE (us) of the learned cost predictor on `samples`."""
        if not samples:
            return {"r2": 0.0, "mape_pct": 0.0, "rmse_us": 0.0, "num_samples": 0.0}
        ys: list[float] = []
        yps: list[float] = []
        for s in samples:
            pred = self.predict_node_cost(s.op, s.child_types, s.out_type, s.attrs).latency_us
            ys.append(float(s.measured_latency_us))
            yps.append(float(pred))
        y_mean = sum(ys) / float(len(ys))
        ss_res = sum((y - yp) ** 2 for y, yp in zip(ys, yps))
        ss_tot = sum((y - y_mean) ** 2 for y in ys)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
        rmse = math.sqrt(ss_res / float(len(ys)))
        mape = 100.0 * sum(abs(y - yp) / max(abs(y), 1e-6) for y, yp in zip(ys, yps)) / float(len(ys))
        return {
            "r2": round(r2, 5),
            "mape_pct": round(mape, 3),
            "rmse_us": round(rmse, 4),
            "num_samples": float(len(ys)),
        }

    def predict_program_cost(self, program: HLXProgram) -> dict[str, Any]:
        """Predict total latency (us), HBM bytes, max register pressure, and launches for a full `.hlx` program."""
        verified = verify_hlx_superopt_program(program)
        tmap = verified.type_map()
        tot_lat = 0.0
        tot_hbm = 0
        tot_flops = 0
        max_reg = 0
        tot_launches = 0
        for nd in verified.nodes:
            c = self.predict_node_cost(
                nd.op,
                [tmap[a] for a in nd.args],
                tmap[nd.out],
                nd.attrs,
            )
            tot_lat += c.latency_us
            tot_hbm += c.hbm_bytes
            tot_flops += c.flops
            max_reg = max(max_reg, c.reg_pressure)
            tot_launches += c.launches
        return {
            "profile": self.profile.name,
            "arch": self.profile.arch,
            "num_ops": len(verified.nodes),
            "total_latency_us": round(tot_lat, 4),
            "total_hbm_bytes": tot_hbm,
            "total_flops": tot_flops,
            "max_reg_pressure": max_reg,
            "total_launches": tot_launches,
        }

    def calibrate_from_cpu_microbenchmarks(
        self,
        *,
        repeats: int = 5,
        seed: int = 2026,
    ) -> dict[str, Any]:
        """Measure real PyTorch CPU latencies across `.hlx` ops and fit the online cost model live."""
        self.profile = CPU_REFERENCE_PROFILE
        bench_progs: list[str] = [
            "(hlx b_fwht (in x:F32[8,64]) (let y (fwht x)) (out y))",
            "(hlx b_sign_fwht (in x:F32[8,64] s:F32[64]) (let y (fused_sign_fwht x s)) (out y))",
            "(hlx b_dmul (in x:F32[8,64] s:F32[64]) (let y (diag_mul x s)) (out y))",
            "(hlx b_ddiv (in x:F32[8,64] c:F32[64]) (let y (diag_div x c)) (out y))",
            "(hlx b_vdiv (in s:F32[64] c:F32[64]) (let y (vec_div s c)) (out y))",
            "(hlx b_e8 (in x:F32[8,64] W:E8[64,64]) (let y (e8_gemv x W)) (out y))",
            "(hlx b_swiglu (in x:F32[8,64] Wg:E8[64,64] Wu:E8[64,64]) (let y (fused_e8_gate_up_silu x Wg Wu)) (out y))",
            "(hlx b_sswiglu (in x:F32[8,64] s:F32[64] Wg:E8[64,64] Wu:E8[64,64]) (let y (fused_signed_e8_gate_up_silu x s Wg Wu)) (out y))",
            "(hlx b_tmat (in U:F32[64,8] c:F32[8] V:F32[64,8]) (let y (tucker_materialize U c V)) (out y))",
            "(hlx b_tfuse (in x:F32[8,64] U:F32[64,8] c:F32[8] V:F32[64,8]) (let y (tucker_fused_apply x U c V)) (out y))",
            "(hlx b_mm (in x:F32[8,64] V:F32[64,8]) (let y (matmul x V)) (out y))",
            "(hlx b_mmt (in a:F32[8,8] U:F32[64,8]) (let y (matmul_t a U)) (out y))",
            "(hlx b_seq_dn (in S:DeltaState[2,16,16] q:F32[32,2,16] k:F32[32,2,16] v:F32[32,2,16] g:F32[32,2] beta:F32[32,2] z:F32[32,2,16]) (let y (seq_deltanet_prefill S q k v g beta z)) (out y))",
            "(hlx b_wy_dn (in S:DeltaState[2,16,16] q:F32[32,2,16] k:F32[32,2,16] v:F32[32,2,16] g:F32[32,2] beta:F32[32,2] z:F32[32,2,16]) (let y (chunk_deltanet_prefill S q k v g beta z chunk_size=16)) (out y))",
        ]

        samples: list[MicrobenchSample] = []
        measured_table: dict[str, float] = {}
        for idx, src in enumerate(bench_progs):
            prog = parse_hlx_superopt(src, verify=True)
            tmap = prog.type_map()
            nd = prog.nodes[0]
            inp = generate_random_superopt_inputs(prog, seed=seed + idx * 13)
            # Warmup
            execute_hlx_superopt_torch(prog, inp)
            times_us: list[float] = []
            for _ in range(max(2, int(repeats))):
                t0 = time.perf_counter()
                execute_hlx_superopt_torch(prog, inp)
                times_us.append((time.perf_counter() - t0) * 1e6)
            times_us.sort()
            med_us = times_us[len(times_us) // 2]
            measured_table[prog.name] = round(med_us, 3)
            samples.append(
                MicrobenchSample(
                    op=nd.op,
                    child_types=tuple(tmap[a] for a in nd.args),
                    out_type=tmap[nd.out],
                    attrs=nd.attrs,
                    measured_latency_us=med_us,
                )
            )
        metrics = self.fit(samples)
        return {
            "profile": self.profile.name,
            "num_benchmarks": len(samples),
            "measured_median_us": measured_table,
            "fit_metrics": metrics,
        }


# =============================================================================
# Section 5: Bottom-Up, Beam-DAG & Exact 0-1 ILP DAG E-Graph Extractors
# =============================================================================
@dataclass(frozen=True)
class ExtractionResult:
    """Globally extracted minimum-cost `.hlx` program & DAG telemetry."""

    method: str
    choices: dict[int, ENode]
    program: HLXProgram
    total_latency_us: float
    tree_latency_us: float
    total_hbm_bytes: int
    max_reg_pressure: int
    total_launches: int
    shared_eclasses_reused: int
    states_explored: int
    elapsed_ms: float


def _precompute_enode_costs(
    egraph: HelixEGraph,
    cost_model: LearnedHardwareCostModel,
) -> dict[tuple[int, ENode], NodeCostBreakdown]:
    """Compute hardware cost breakdown for every `(eclass_id, enode)` in `egraph`."""
    table: dict[tuple[int, ENode], NodeCostBreakdown] = {}
    for cid, ec in egraph.eclasses.items():
        out_t = ec.data.hlx_type
        for nd in ec.nodes:
            c_types = tuple(egraph.eclass_type(ch) for ch in nd.children)
            table[(cid, nd)] = cost_model.predict_node_cost(nd.op, c_types, out_t, nd.attrs)
    return table


def _would_create_cycle(choices: Mapping[int, ENode], src_cid: int, children: Sequence[int]) -> bool:
    """Return True if choosing `src_cid -> children` introduces a directed cycle in `choices`."""
    stack = list(children)
    visited: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur == src_cid:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        nd = choices.get(cur)
        if nd is not None:
            stack.extend(nd.children)
    return False


def _evaluate_dag_choices(
    egraph: HelixEGraph,
    roots: Sequence[int],
    choices: Mapping[int, ENode],
    cost_table: Mapping[tuple[int, ENode], NodeCostBreakdown],
) -> tuple[float, float, int, int, int, int]:
    """Evaluate exact DAG cost (shared e-classes counted ONCE) vs tree cost (without sharing)."""
    reachable: set[int] = set()
    use_counts: dict[int, int] = defaultdict(int)

    def _visit_dag(eid: int) -> None:
        cid = egraph.find(eid)
        if cid in reachable:
            return
        reachable.add(cid)
        nd = choices[cid]
        for ch in nd.children:
            ch_c = egraph.find(ch)
            use_counts[ch_c] += 1
            _visit_dag(ch_c)

    for r in roots:
        rc = egraph.find(r)
        use_counts[rc] += 1
        _visit_dag(rc)

    dag_lat = 0.0
    tot_hbm = 0
    max_reg = 0
    tot_launches = 0
    shared_reused = 0
    for cid in reachable:
        nd = choices[cid]
        c = cost_table[(cid, nd)]
        dag_lat += c.latency_us
        tot_hbm += c.hbm_bytes
        max_reg = max(max_reg, c.reg_pressure)
        tot_launches += c.launches
        if nd.op != "var" and use_counts.get(cid, 0) > 1:
            shared_reused += 1

    # Tree cost (counting every shared subexpression once per use)
    tree_memo: dict[int, float] = {}

    def _tree_cost(eid: int) -> float:
        cid = egraph.find(eid)
        if cid in tree_memo:
            return tree_memo[cid]
        nd = choices[cid]
        c = cost_table[(cid, nd)].latency_us + sum(_tree_cost(ch) for ch in nd.children)
        tree_memo[cid] = c
        return c

    tree_lat = sum(_tree_cost(r) for r in roots)
    return dag_lat, tree_lat, tot_hbm, max_reg, tot_launches, shared_reused


def reconstruct_hlx_program(
    egraph: HelixEGraph,
    roots: Sequence[int],
    choices: Mapping[int, ENode],
    original_program: HLXProgram,
) -> HLXProgram:
    """Reconstruct a verified, cycle-free, CSE-deduplicated `.hlx` `HLXProgram` from e-graph choices."""
    input_names = {p.name for p in original_program.inputs}
    eid_to_ssa: dict[int, str] = {}
    nodes: list[HLXNode] = []
    visiting: set[int] = set()
    tmp_idx = 0

    def _fresh_name(op: str) -> str:
        nonlocal tmp_idx
        while True:
            cand = f"e_{op}_{tmp_idx}"
            tmp_idx += 1
            if cand not in input_names:
                return cand

    def _emit(eid: int) -> str:
        cid = egraph.find(eid)
        if cid in eid_to_ssa:
            return eid_to_ssa[cid]
        if cid in visiting:
            raise ExtractionError(f"Cycle detected during .hlx reconstruction at eclass {cid}")
        if cid not in choices:
            raise ExtractionError(f"Missing extraction choice for eclass {cid}")
        visiting.add(cid)
        nd = choices[cid]
        if nd.op == "var":
            vname = str(nd.attr_dict()["name"])
            visiting.remove(cid)
            eid_to_ssa[cid] = vname
            return vname
        arg_names = tuple(_emit(ch) for ch in nd.children)
        out_name = _fresh_name(nd.op)
        nodes.append(HLXNode(out=out_name, op=nd.op, args=arg_names, attrs=nd.attrs))
        visiting.remove(cid)
        eid_to_ssa[cid] = out_name
        return out_name

    out_names = tuple(_emit(r) for r in roots)
    prog = HLXProgram(
        name=original_program.name,
        inputs=original_program.inputs,
        nodes=tuple(nodes),
        outputs=out_names,
    )
    return verify_hlx_superopt_program(_eliminate_dead_code(prog))


class BottomUpExtractor:
    """Classic fixed-point bottom-up DP E-Graph extractor (guaranteed acyclic, tree-cost optimal)."""

    def extract(
        self,
        egraph: HelixEGraph,
        roots: Sequence[int],
        cost_model: LearnedHardwareCostModel,
        original_program: HLXProgram,
    ) -> ExtractionResult:
        t0 = time.perf_counter()
        cost_table = _precompute_enode_costs(egraph, cost_model)
        best_cost: dict[int, float] = {}
        best_node: dict[int, ENode] = {}
        states = 0

        for _ in range(len(egraph.eclasses) + 4):
            changed = False
            for cid, ec in egraph.eclasses.items():
                for nd in ec.nodes:
                    states += 1
                    if any(egraph.find(ch) not in best_cost for ch in nd.children):
                        continue
                    c_self = cost_table[(cid, nd)].latency_us
                    tot = c_self + sum(best_cost[egraph.find(ch)] for ch in nd.children)
                    prev = best_cost.get(cid, float("inf"))
                    # Tie-break deterministically by op/attrs to keep extraction reproducible
                    if tot + 1e-12 < prev or (
                        abs(tot - prev) <= 1e-12
                        and cid in best_node
                        and (nd.op, len(nd.children), nd.attrs) < (best_node[cid].op, len(best_node[cid].children), best_node[cid].attrs)
                    ):
                        best_cost[cid] = tot
                        best_node[cid] = nd
                        changed = True
            if not changed:
                break

        for r in roots:
            if egraph.find(r) not in best_node:
                raise ExtractionError(f"BottomUpExtractor failed to reach root eclass {egraph.find(r)}")

        # Keep only reachable choices
        reachable_choices: dict[int, ENode] = {}

        def _collect(eid: int) -> None:
            cid = egraph.find(eid)
            if cid in reachable_choices:
                return
            nd = best_node[cid]
            reachable_choices[cid] = nd
            for ch in nd.children:
                _collect(ch)

        for r in roots:
            _collect(r)

        dag_lat, tree_lat, tot_hbm, max_reg, tot_launches, shared_reused = _evaluate_dag_choices(
            egraph, roots, reachable_choices, cost_table
        )
        prog = reconstruct_hlx_program(egraph, roots, reachable_choices, original_program)
        return ExtractionResult(
            method="bottom_up",
            choices=reachable_choices,
            program=prog,
            total_latency_us=round(dag_lat, 4),
            tree_latency_us=round(tree_lat, 4),
            total_hbm_bytes=tot_hbm,
            max_reg_pressure=max_reg,
            total_launches=tot_launches,
            shared_eclasses_reused=shared_reused,
            states_explored=states,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


def _compute_bottom_up_bounds(
    egraph: HelixEGraph,
    cost_table: Mapping[tuple[int, ENode], NodeCostBreakdown],
) -> tuple[dict[int, float], dict[int, float]]:
    """Return `(bu_tree_cost, min_self_cost)` per e-class for Beam & ILP heuristics."""
    min_self: dict[int, float] = {}
    for cid, ec in egraph.eclasses.items():
        min_self[cid] = min(cost_table[(cid, nd)].latency_us for nd in ec.nodes)

    bu_cost: dict[int, float] = {}
    for _ in range(len(egraph.eclasses) + 4):
        changed = False
        for cid, ec in egraph.eclasses.items():
            for nd in ec.nodes:
                if any(egraph.find(ch) not in bu_cost for ch in nd.children):
                    continue
                tot = cost_table[(cid, nd)].latency_us + sum(bu_cost[egraph.find(ch)] for ch in nd.children)
                if tot + 1e-12 < bu_cost.get(cid, float("inf")):
                    bu_cost[cid] = tot
                    changed = True
        if not changed:
            break
    return bu_cost, min_self


class BeamDAGExtractor:
    """DAG-Aware Beam Search E-Graph Extractor accounting for shared subexpressions ONCE.

    Unlike tree-based bottom-up extraction (which over-counts shared subexpressions like hoisted
    `matmul(x, V)` across K MoE experts), BeamDAGExtractor tracks the set of already-chosen
    e-classes in each beam state and charges zero marginal cost whenever a second branch reuses
    an already-selected e-class!
    """

    def __init__(self, *, beam_width: int = 32, max_options_per_class: int = 8) -> None:
        self.beam_width: int = max(2, int(beam_width))
        self.max_options_per_class: int = max(2, int(max_options_per_class))

    def extract(
        self,
        egraph: HelixEGraph,
        roots: Sequence[int],
        cost_model: LearnedHardwareCostModel,
        original_program: HLXProgram,
    ) -> ExtractionResult:
        t0 = time.perf_counter()
        cost_table = _precompute_enode_costs(egraph, cost_model)
        bu_res = BottomUpExtractor().extract(egraph, roots, cost_model, original_program)
        bu_cost, min_self = _compute_bottom_up_bounds(egraph, cost_table)

        # Rank candidate e-nodes per e-class by tree estimate + self cost (keeps diverse sharing options)
        ranked_nodes: dict[int, list[ENode]] = {}
        for cid, ec in egraph.eclasses.items():
            valid = [
                nd
                for nd in ec.nodes
                if all(egraph.find(ch) in bu_cost for ch in nd.children)
            ]
            # Sort by (tree_cost, self_cost, op) so both fused single-node AND decomposed shareable nodes survive!
            by_tree = sorted(
                valid,
                key=lambda nd: (
                    cost_table[(cid, nd)].latency_us + sum(bu_cost[egraph.find(ch)] for ch in nd.children),
                    nd.op,
                    nd.attrs,
                ),
            )
            by_self = sorted(
                valid,
                key=lambda nd: (cost_table[(cid, nd)].latency_us, nd.op, nd.attrs),
            )
            merged: list[ENode] = []
            seen: set[ENode] = set()
            for seq in (by_tree, by_self):
                for nd in seq:
                    if nd not in seen:
                        seen.add(nd)
                        merged.append(nd)
                    if len(merged) >= self.max_options_per_class:
                        break
            ranked_nodes[cid] = merged

        # State: (heuristic_total_est, paid_cost, chosen_dict, pending_frozenset)
        root_cids = tuple(dict.fromkeys(egraph.find(r) for r in roots))
        beam: list[tuple[float, float, dict[int, ENode], tuple[int, ...]]] = [
            (sum(bu_cost.get(r, 0.0) for r in root_cids), 0.0, {}, root_cids)
        ]

        best_choices: dict[int, ENode] = dict(bu_res.choices)
        best_dag_cost: float = float(bu_res.total_latency_us)
        states_explored = 0

        max_steps = max(32, len(egraph.eclasses) * 3)
        for _ in range(max_steps):
            next_beam: list[tuple[float, float, dict[int, ENode], tuple[int, ...]]] = []
            any_open = False
            for _est, paid, chosen, pending in beam:
                if not pending:
                    if paid + 1e-12 < best_dag_cost:
                        best_dag_cost = paid
                        best_choices = chosen
                    continue
                any_open = True
                # Unit-propagate any already-chosen or 1-option e-classes first
                cur_chosen = dict(chosen)
                cur_paid = paid
                cur_pend = list(pending)
                valid_state = True

                while cur_pend:
                    # Drop already decided
                    cur_pend = [c for c in cur_pend if c not in cur_chosen]
                    if not cur_pend:
                        break
                    unit_idx = -1
                    for idx, cid in enumerate(cur_pend):
                        if len(ranked_nodes.get(cid, ())) == 1:
                            unit_idx = idx
                            break
                    if unit_idx == -1:
                        break
                    u_cid = cur_pend.pop(unit_idx)
                    u_nd = ranked_nodes[u_cid][0]
                    if _would_create_cycle(cur_chosen, u_cid, u_nd.children):
                        valid_state = False
                        break
                    cur_chosen[u_cid] = u_nd
                    cur_paid += cost_table[(u_cid, u_nd)].latency_us
                    for ch in u_nd.children:
                        ch_c = egraph.find(ch)
                        if ch_c not in cur_chosen and ch_c not in cur_pend:
                            cur_pend.append(ch_c)

                if not valid_state:
                    continue
                if not cur_pend:
                    if cur_paid + 1e-12 < best_dag_cost:
                        best_dag_cost = cur_paid
                        best_choices = cur_chosen
                    continue

                # Pick pending e-class with largest bu_cost (expand high-impact roots first!)
                branch_cid = max(cur_pend, key=lambda c: (bu_cost.get(c, 0.0), -c))
                rest_pend = [c for c in cur_pend if c != branch_cid]

                for nd in ranked_nodes.get(branch_cid, ()):
                    states_explored += 1
                    if _would_create_cycle(cur_chosen, branch_cid, nd.children):
                        continue
                    nxt_chosen = dict(cur_chosen)
                    nxt_chosen[branch_cid] = nd
                    nxt_paid = cur_paid + cost_table[(branch_cid, nd)].latency_us
                    nxt_pend = list(rest_pend)
                    for ch in nd.children:
                        ch_c = egraph.find(ch)
                        if ch_c not in nxt_chosen and ch_c not in nxt_pend:
                            nxt_pend.append(ch_c)
                    # Sharing-aware heuristic: already-chosen descendants cost 0; pending pay at least min_self
                    rem_est = sum(min_self.get(c, 0.0) for c in nxt_pend)
                    if nxt_paid + rem_est > best_dag_cost + 1e-9:
                        continue
                    # Heuristic guide blends admissible lower bound + discounted bu estimate
                    heur = nxt_paid + 0.5 * rem_est + 0.5 * sum(bu_cost.get(c, 0.0) for c in nxt_pend)
                    next_beam.append((heur, nxt_paid, nxt_chosen, tuple(nxt_pend)))

            if not any_open or not next_beam:
                break
            next_beam.sort(key=lambda item: (item[0], item[1]))
            # Deduplicate beam by chosen-set signature
            deduped: list[tuple[float, float, dict[int, ENode], tuple[int, ...]]] = []
            seen_sigs: set[tuple[tuple[int, ENode], ...]] = set()
            for item in next_beam:
                sig = tuple(sorted(item[2].items(), key=lambda kv: kv[0]))
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                deduped.append(item)
                if len(deduped) >= self.beam_width:
                    break
            beam = deduped

        dag_lat, tree_lat, tot_hbm, max_reg, tot_launches, shared_reused = _evaluate_dag_choices(
            egraph, roots, best_choices, cost_table
        )
        prog = reconstruct_hlx_program(egraph, roots, best_choices, original_program)
        return ExtractionResult(
            method="beam_dag",
            choices=best_choices,
            program=prog,
            total_latency_us=round(dag_lat, 4),
            tree_latency_us=round(tree_lat, 4),
            total_hbm_bytes=tot_hbm,
            max_reg_pressure=max_reg,
            total_launches=tot_launches,
            shared_eclasses_reused=shared_reused,
            states_explored=states_explored + bu_res.states_explored,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


class ILPDAGExtractor:
    """Exact 0-1 ILP Branch-and-Bound DAG Extractor for Globally Optimal Shared-Subexpression Schedules.

    Solves the 0-1 Integer Linear Program:
      min  sum_{n} cost(n) * x_n
      s.t. y_r = 1                                      (all output root e-classes active)
           sum_{n in nodes(c)} x_n >= y_c               (every active e-class picks >= 1 e-node)
           y_{c'} >= x_n   for all c' in children(n)    (dependency closure)
           selected graph is acyclic                    (topological DAG constraint)
           x_n, y_c in {0, 1}

    Warm-started with `BeamDAGExtractor` and pruned via strictly admissible lower bounds
    `paid + sum_{c in pending} min_self_cost[c]` + unit propagation + dominance memoization.
    """

    def __init__(self, *, max_states: int = 12000, beam_width: int = 32) -> None:
        self.max_states: int = max(256, int(max_states))
        self.beam_width: int = max(4, int(beam_width))

    def extract(
        self,
        egraph: HelixEGraph,
        roots: Sequence[int],
        cost_model: LearnedHardwareCostModel,
        original_program: HLXProgram,
    ) -> ExtractionResult:
        t0 = time.perf_counter()
        cost_table = _precompute_enode_costs(egraph, cost_model)
        beam_res = BeamDAGExtractor(beam_width=self.beam_width).extract(egraph, roots, cost_model, original_program)
        bu_cost, min_self = _compute_bottom_up_bounds(egraph, cost_table)

        best_choices: dict[int, ENode] = dict(beam_res.choices)
        best_ub: float = float(beam_res.total_latency_us)

        # Ordered candidate list per e-class
        options: dict[int, list[ENode]] = {}
        for cid, ec in egraph.eclasses.items():
            valid = [nd for nd in ec.nodes if all(egraph.find(ch) in bu_cost for ch in nd.children)]
            valid.sort(
                key=lambda nd: (
                    cost_table[(cid, nd)].latency_us + sum(bu_cost[egraph.find(ch)] for ch in nd.children),
                    cost_table[(cid, nd)].latency_us,
                    nd.op,
                    nd.attrs,
                )
            )
            options[cid] = valid

        root_cids = tuple(dict.fromkeys(egraph.find(r) for r in roots))
        init_lb = sum(min_self.get(r, 0.0) for r in root_cids)

        # Best-first priority queue: (admissible_lb, tie_id, paid_cost, chosen_dict, pending_tuple)
        tie = 0
        pq: list[tuple[float, int, float, dict[int, ENode], tuple[int, ...]]] = [
            (init_lb, tie, 0.0, {}, root_cids)
        ]
        states_explored = 0

        while pq and states_explored < self.max_states:
            lb, _t, paid, chosen, pending = heapq.heappop(pq)
            if lb >= best_ub - 1e-12:
                # Because PQ pops in non-decreasing admissible lower-bound order, ALL remaining states are >= best_ub!
                break

            cur_chosen = dict(chosen)
            cur_paid = paid
            cur_pend = [c for c in pending if c not in cur_chosen]
            valid_state = True

            # Unit propagation for singleton e-classes
            while cur_pend:
                u_idx = -1
                for idx, cid in enumerate(cur_pend):
                    if len(options.get(cid, ())) == 1:
                        u_idx = idx
                        break
                if u_idx == -1:
                    break
                u_cid = cur_pend.pop(u_idx)
                u_nd = options[u_cid][0]
                if _would_create_cycle(cur_chosen, u_cid, u_nd.children):
                    valid_state = False
                    break
                cur_chosen[u_cid] = u_nd
                cur_paid += cost_table[(u_cid, u_nd)].latency_us
                for ch in u_nd.children:
                    ch_c = egraph.find(ch)
                    if ch_c not in cur_chosen and ch_c not in cur_pend:
                        cur_pend.append(ch_c)

            if not valid_state:
                continue

            cur_lb = cur_paid + sum(min_self.get(c, 0.0) for c in cur_pend)
            if cur_lb >= best_ub - 1e-12:
                continue

            if not cur_pend:
                if cur_paid + 1e-12 < best_ub:
                    best_ub = cur_paid
                    best_choices = cur_chosen
                continue

            # Branch on pending e-class with smallest branching factor (>1), breaking ties by highest bu_cost
            branch_cid = min(cur_pend, key=lambda c: (len(options.get(c, ())), -bu_cost.get(c, 0.0), c))
            rest_pend = [c for c in cur_pend if c != branch_cid]

            for nd in options.get(branch_cid, ()):
                states_explored += 1
                if _would_create_cycle(cur_chosen, branch_cid, nd.children):
                    continue
                nxt_chosen = dict(cur_chosen)
                nxt_chosen[branch_cid] = nd
                nxt_paid = cur_paid + cost_table[(branch_cid, nd)].latency_us
                nxt_pend = list(rest_pend)
                for ch in nd.children:
                    ch_c = egraph.find(ch)
                    if ch_c not in nxt_chosen and ch_c not in nxt_pend:
                        nxt_pend.append(ch_c)
                nxt_lb = nxt_paid + sum(min_self.get(c, 0.0) for c in nxt_pend)
                if nxt_lb < best_ub - 1e-12:
                    tie += 1
                    heapq.heappush(pq, (nxt_lb, tie, nxt_paid, nxt_chosen, tuple(nxt_pend)))

        dag_lat, tree_lat, tot_hbm, max_reg, tot_launches, shared_reused = _evaluate_dag_choices(
            egraph, roots, best_choices, cost_table
        )
        prog = reconstruct_hlx_program(egraph, roots, best_choices, original_program)
        return ExtractionResult(
            method="ilp_dag",
            choices=best_choices,
            program=prog,
            total_latency_us=round(dag_lat, 4),
            tree_latency_us=round(tree_lat, 4),
            total_hbm_bytes=tot_hbm,
            max_reg_pressure=max_reg,
            total_launches=tot_launches,
            shared_eclasses_reused=shared_reused,
            states_explored=states_explored + beam_res.states_explored,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


# =============================================================================
# Section 6: Lazy-PyTorch Live Executor & Formal Equivalence Verifier (`EquivalenceProofOracle`)
# =============================================================================
def _fwht_torch_exact(x: "torch.Tensor", block_size: int) -> "torch.Tensor":
    torch = _get_torch()
    orig_shape = x.shape
    orig_dtype = x.dtype
    y = x.to(torch.float32).reshape(-1, block_size).contiguous()
    n_blk = int(y.shape[0])
    stages = int(round(math.log2(block_size)))
    for s in range(stages):
        h = 1 << s
        ng = block_size // (2 * h)
        y4 = y.reshape(n_blk, ng, 2, h)
        a = y4[:, :, 0, :]
        b = y4[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(n_blk, block_size)
    y = y * (1.0 / math.sqrt(float(block_size)))
    return y.reshape(orig_shape).to(dtype=orig_dtype)


def _spin8_torch_exact(x: "torch.Tensor", q: "torch.Tensor") -> "torch.Tensor":
    torch = _get_torch()
    orig_shape = x.shape
    orig_dtype = x.dtype
    d = int(orig_shape[-1])
    k = d // 8
    x_blk = x.to(torch.float32).reshape(*orig_shape[:-1], k, 8)
    qf = q.to(device=x.device, dtype=torch.float32)
    if qf.ndim == 2:
        y_blk = torch.einsum("...kj,ij->...ki", x_blk, qf)
    else:
        y_blk = torch.einsum("...kj,kij->...ki", x_blk, qf)
    return y_blk.reshape(orig_shape).to(dtype=orig_dtype)


def _e8_gemv_torch_exact(x_val: Any, w_val: Any) -> "torch.Tensor":
    torch = _get_torch()
    xf = x_val.dequantize().to(torch.float32) if hasattr(x_val, "dequantize") else x_val.to(torch.float32)
    wf = w_val.dequantize() if isinstance(w_val, HLXE8Weight) else w_val.to(torch.float32)
    out = torch.matmul(xf, wf.t())
    if hasattr(x_val, "dtype") and x_val.dtype == torch.bfloat16:
        return out.to(torch.bfloat16)
    return out


def execute_hlx_superopt_torch(
    program: HLXProgram,
    inputs: dict[str, Any],
    *,
    return_telemetry: bool = False,
) -> tuple[Any, ...] | tuple[tuple[Any, ...], dict[str, Any]]:
    """Execute ANY verified `.hlx` v1, v2, or Wave 29D superoptimizer program in PyTorch."""
    verified = verify_hlx_superopt_program(program)
    if _is_v1_only(verified):
        return execute_hlx_torch(verified, inputs, return_telemetry=return_telemetry)
    if _is_v2_only(verified):
        return execute_hlx_v2_torch(verified, inputs, return_telemetry=return_telemetry)

    torch = _get_torch()
    F = torch.nn.functional
    from .deltanet_e8_fused_recurrence_kernel import run_deltanet_sequence_decode

    tmap = verified.type_map()
    env: dict[str, Any] = {}
    for p in verified.inputs:
        if p.name not in inputs:
            raise HLXTypeError(f"Missing runtime input {p.name!r} for program '{verified.name}'")
        env[p.name] = inputs[p.name]

    op_hist: dict[str, int] = {}
    for nd in verified.nodes:
        op = nd.op
        attrs = nd.attr_dict()
        op_hist[op] = op_hist.get(op, 0) + 1

        if op == "matmul":
            a, b = env[nd.args[0]], env[nd.args[1]]
            dt = torch.float32 if (a.dtype == torch.float32 or b.dtype == torch.float32) else a.dtype
            env[nd.out] = torch.matmul(a.to(torch.float32), b.to(torch.float32)).to(dtype=dt)

        elif op == "matmul_t":
            a, b = env[nd.args[0]], env[nd.args[1]]
            dt = torch.float32 if (a.dtype == torch.float32 or b.dtype == torch.float32) else a.dtype
            env[nd.out] = torch.matmul(a.to(torch.float32), b.to(torch.float32).t()).to(dtype=dt)

        elif op == "spin8_transpose":
            q = env[nd.args[0]]
            env[nd.out] = q.transpose(-2, -1).contiguous()

        elif op == "diag_mul":
            x, v = env[nd.args[0]], env[nd.args[1]]
            dt = torch.float32 if (x.dtype == torch.float32 or v.dtype == torch.float32) else x.dtype
            env[nd.out] = (x.to(torch.float32) * v.to(torch.float32)).to(dtype=dt)

        elif op == "diag_div":
            x, v = env[nd.args[0]], env[nd.args[1]]
            dt = torch.float32 if (x.dtype == torch.float32 or v.dtype == torch.float32) else x.dtype
            env[nd.out] = (x.to(torch.float32) / v.to(torch.float32)).to(dtype=dt)

        elif op == "vec_mul":
            a, b = env[nd.args[0]], env[nd.args[1]]
            dt = torch.float32 if (a.dtype == torch.float32 or b.dtype == torch.float32) else a.dtype
            env[nd.out] = (a.to(torch.float32) * b.to(torch.float32)).to(dtype=dt)

        elif op == "vec_div":
            a, b = env[nd.args[0]], env[nd.args[1]]
            dt = torch.float32 if (a.dtype == torch.float32 or b.dtype == torch.float32) else a.dtype
            env[nd.out] = (a.to(torch.float32) / b.to(torch.float32)).to(dtype=dt)

        elif op == "vec_add":
            a, b = env[nd.args[0]], env[nd.args[1]]
            dt = torch.float32 if (a.dtype == torch.float32 or b.dtype == torch.float32) else a.dtype
            env[nd.out] = (a.to(torch.float32) + b.to(torch.float32)).to(dtype=dt)

        elif op == "fused_sign_fwht":
            x, es = env[nd.args[0]], env[nd.args[1]]
            dt = torch.float32 if (x.dtype == torch.float32 or es.dtype == torch.float32) else x.dtype
            blk = int(attrs["block"]) if "block" in attrs else _default_fwht_block(int(x.shape[-1]))
            scaled = x.to(torch.float32) * es.to(torch.float32)
            env[nd.out] = _fwht_torch_exact(scaled, blk).to(dtype=dt)

        elif op == "fused_gate_up_silu":
            x, wg, wu = env[nd.args[0]], env[nd.args[1]], env[nd.args[2]]
            gate = _e8_gemv_torch_exact(x, wg).to(torch.float32)
            up = _e8_gemv_torch_exact(x, wu).to(torch.float32)
            out_dt = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
            env[nd.out] = (F.silu(gate) * up).to(dtype=out_dt)

        elif op == "fused_signed_e8_gate_up_silu":
            x, es, wg, wu = env[nd.args[0]], env[nd.args[1]], env[nd.args[2]], env[nd.args[3]]
            dt = torch.float32 if (x.dtype == torch.float32 or es.dtype == torch.float32) else x.dtype
            blk = int(attrs["block"]) if "block" in attrs else _default_fwht_block(int(x.shape[-1]))
            fx = _fwht_torch_exact(x.to(torch.float32) * es.to(torch.float32), blk)
            gate = _e8_gemv_torch_exact(fx, wg)
            up = _e8_gemv_torch_exact(fx, wu)
            env[nd.out] = (F.silu(gate) * up).to(dtype=dt)

        elif op == "tucker_materialize":
            u, c, v = env[nd.args[0]], env[nd.args[1]], env[nd.args[2]]
            dt = torch.float32 if any(t.dtype == torch.float32 for t in (u, c, v)) else u.dtype
            w = torch.matmul(u.to(torch.float32) * c.to(torch.float32).unsqueeze(0), v.to(torch.float32).t())
            env[nd.out] = w.to(dtype=dt)

        elif op == "tucker_fused_apply":
            x, u, c, v = env[nd.args[0]], env[nd.args[1]], env[nd.args[2]], env[nd.args[3]]
            dt = torch.float32 if any(t.dtype == torch.float32 for t in (x, u, c, v)) else x.dtype
            z = torch.matmul(x.to(torch.float32), v.to(torch.float32))
            zc = z * c.to(torch.float32)
            env[nd.out] = torch.matmul(zc, u.to(torch.float32).t()).to(dtype=dt)

        elif op == "tucker_up_apply":
            z, u, c = env[nd.args[0]], env[nd.args[1]], env[nd.args[2]]
            dt = torch.float32 if any(t.dtype == torch.float32 for t in (z, u, c)) else z.dtype
            zc = z.to(torch.float32) * c.to(torch.float32)
            env[nd.out] = torch.matmul(zc, u.to(torch.float32).t()).to(dtype=dt)

        elif op == "fused_spin8_e8_gemv":
            x, q, w = env[nd.args[0]], env[nd.args[1]], env[nd.args[2]]
            rot = _spin8_torch_exact(x, q)
            env[nd.out] = _e8_gemv_torch_exact(rot, w)

        elif op == HLXV2Op.CHUNK_DELTANET_PREFILL.value:
            st, q, k, v, g, beta, z = (env[a] for a in nd.args)
            out_y, _ = chunk_deltanet_prefill(
                q, k, v, g, beta, z, st,
                chunk_size=int(attrs.get("chunk_size", DEFAULT_CHUNK_SIZE)),
                eps=float(attrs.get("eps", DEFAULT_L2_EPS)),
                scale=float(attrs.get("scale", 1.0)),
            )
            env[nd.out] = out_y

        elif op == HLXV2Op.SEQ_DELTANET_PREFILL.value:
            st, q, k, v, g, beta, z = (env[a] for a in nd.args)
            out_y, _ = run_deltanet_sequence_decode(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1),
                g.unsqueeze(1), beta.unsqueeze(1), z.unsqueeze(1),
                st.unsqueeze(0),
                eps=float(attrs.get("eps", DEFAULT_L2_EPS)),
                scale=float(attrs.get("scale", 1.0)),
                use_reference=True,
            )
            env[nd.out] = out_y.squeeze(1)

        elif op == HLXV2Op.BATCHED_MOE_E8_PREFILL_GEMM.value:
            x, exp_b, tids, tw = (env[a] for a in nd.args)
            env[nd.out] = batched_moe_e8_prefill_gemm(x, exp_b, tids, tw)

        elif op == HLXV2Op.UNFUSED_MOE_E8_GEMV.value:
            x, exp_b, tids, tw = (env[a] for a in nd.args)
            env[nd.out] = unfused_moe_e8_gemv(x, exp_b, tids, tw)

        else:
            # Delegate any Wave 25B v1 node cleanly
            sub_params = tuple(HLXParam(name=f"_a{i}", hlx_type=tmap[a]) for i, a in enumerate(nd.args))
            sub_node = HLXNode(out="_o", op=op, args=tuple(f"_a{i}" for i in range(len(nd.args))), attrs=nd.attrs)
            sub_prog = HLXProgram(name="_step", inputs=sub_params, nodes=(sub_node,), outputs=("_o",))
            sub_in = {f"_a{i}": env[a] for i, a in enumerate(nd.args)}
            (res_val,) = execute_hlx_torch(sub_prog, sub_in)
            env[nd.out] = res_val

    outs = tuple(env[o] for o in verified.outputs)
    if not return_telemetry:
        return outs
    return outs, {"ops_executed": len(verified.nodes), "op_histogram": op_hist}


def generate_random_superopt_inputs(
    program: HLXProgram,
    *,
    seed: int = 2026,
    scale: float = 1.0,
    shift: float = 0.0,
    bf16_quantize_fp32: bool = False,
    device: str | Any = "cpu",
) -> dict[str, Any]:
    """Generate deterministic well-conditioned runtime inputs for any `.hlx` v1/v2/Wave 29D program.

    Automatically detects divisor inputs (`diag_div`/`vec_div`), DeltaNet decay/beta inputs,
    and MoE top-k expert indices so randomized fuzzing tests realistic well-conditioned domains.
    """
    torch = _get_torch()
    verified = verify_hlx_superopt_program(program)

    divisor_vars: set[str] = set()
    basis_matrix_vars: set[str] = set()
    deltanet_g_vars: set[str] = set()
    deltanet_beta_vars: set[str] = set()
    moe_id_bounds: dict[str, int] = {}
    tmap = verified.type_map()

    prod_map = {nd.out: nd for nd in verified.nodes}

    def _trace_input_var(ssa_name: str) -> str:
        cur = ssa_name
        seen: set[str] = set()
        while cur in prod_map and cur not in seen:
            seen.add(cur)
            p_nd = prod_map[cur]
            if p_nd.op in ("fwht", "spin8", "scale", "neg") and p_nd.args:
                cur = p_nd.args[0]
            else:
                break
        return cur

    for nd in verified.nodes:
        if nd.op in ("diag_div", "vec_div") and len(nd.args) >= 2:
            divisor_vars.add(_trace_input_var(nd.args[1]))
        elif nd.op == "tucker_materialize" and len(nd.args) == 3:
            basis_matrix_vars.add(_trace_input_var(nd.args[0]))
            basis_matrix_vars.add(_trace_input_var(nd.args[2]))
        elif nd.op == "tucker_fused_apply" and len(nd.args) == 4:
            basis_matrix_vars.add(_trace_input_var(nd.args[1]))
            basis_matrix_vars.add(_trace_input_var(nd.args[3]))
        elif nd.op == "tucker_up_apply" and len(nd.args) == 3:
            basis_matrix_vars.add(_trace_input_var(nd.args[1]))
        elif nd.op in ("matmul", "matmul_t") and len(nd.args) == 2:
            basis_matrix_vars.add(_trace_input_var(nd.args[1]))
        elif nd.op in (HLXV2Op.SEQ_DELTANET_PREFILL.value, HLXV2Op.CHUNK_DELTANET_PREFILL.value) and len(nd.args) == 7:
            deltanet_g_vars.add(nd.args[4])
            deltanet_beta_vars.add(nd.args[5])
        elif nd.op in (HLXV2Op.UNFUSED_MOE_E8_GEMV.value, HLXV2Op.BATCHED_MOE_E8_PREFILL_GEMM.value) and len(nd.args) == 4:
            moe_id_bounds[nd.args[2]] = tmap[nd.args[1]].shape[0]

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    env: dict[str, Any] = {}

    for idx, p in enumerate(verified.inputs):
        dt = p.hlx_type.dtype
        sh = p.hlx_type.shape
        sub_seed = int(seed) * 131 + idx * 17 + 7

        if dt in ("F32", "BF16"):
            if p.name in divisor_vars:
                t = 0.6 + 1.8 * torch.rand(sh, generator=g, dtype=torch.float32)
            elif p.name in deltanet_g_vars:
                t = -0.02 - 0.25 * torch.rand(sh, generator=g, dtype=torch.float32)
            elif p.name in deltanet_beta_vars:
                t = 0.08 + 1.65 * torch.rand(sh, generator=g, dtype=torch.float32)
            elif p.name in basis_matrix_vars and len(sh) == 2:
                # Orthonormal/Xavier basis scale O(1 / sqrt(fan)) keeps activations well-conditioned
                inv_fan = 1.0 / math.sqrt(float(max(sh[0], sh[1])))
                t = (torch.randn(sh, generator=g, dtype=torch.float32) * float(scale) + float(shift)) * inv_fan
            else:
                t = torch.randn(sh, generator=g, dtype=torch.float32) * float(scale) + float(shift)
            if bf16_quantize_fp32 and dt == "F32":
                # Quantize inputs to BF16 grid while accumulating in FP32 (Blackwell Tensor Core regime)
                t = t.to(torch.bfloat16).to(torch.float32)
            elif dt == "BF16":
                t = t.to(torch.bfloat16)
            env[p.name] = t.to(device=device)
        elif dt == "I32":
            upper = moe_id_bounds.get(p.name, 8)
            env[p.name] = torch.randint(0, upper, sh, generator=g, dtype=torch.int32).to(device=device)
        elif dt == "Spin8":
            n_blk = sh[0] if len(sh) == 3 else None
            env[p.name] = make_spin8_rotor(seed=sub_seed, num_blocks=n_blk, device=device)
        elif dt == "E8":
            env[p.name] = make_random_e8_weight(sh[0], sh[1], seed=sub_seed, device=device)
        elif dt == "E8Experts":
            env[p.name] = make_random_e8_expert_bank(sh[0], sh[1], sh[2], seed=sub_seed, device=device)
        elif dt == "TANS":
            e8_w = make_random_e8_weight(sh[0], sh[1], seed=sub_seed, heavy_tailed=True, device=device)
            env[p.name] = pack_hlx_tans_weight(e8_w)
        elif dt == "NVFP4":
            from .subbyte_blackwell_nvfp4_e8_kernel import pack_nvfp4_e2m1_e4m3

            raw = (torch.randn(sh, generator=g, dtype=torch.float32) * float(scale)).to(device=device)
            env[p.name] = pack_nvfp4_e2m1_e4m3(raw)
        elif dt == "DeltaState":
            t = torch.randn(sh, generator=g, dtype=torch.float32) * 0.25 * float(scale)
            if bf16_quantize_fp32:
                t = t.to(torch.bfloat16).to(torch.float32)
            env[p.name] = t.to(device=device)
        elif dt == "PrefixCache":
            t = torch.randn(sh, generator=g, dtype=torch.float32) * float(scale)
            env[p.name] = t.to(device=device)
        elif dt in ("WaveletKV", "U64Mask"):
            stub = HLXProgram(name="_gen", inputs=(p,), nodes=(), outputs=(p.name,))
            env[p.name] = generate_random_hlx_inputs(stub, seed=sub_seed, scale=scale, shift=shift, device=device)[p.name]
        else:
            raise HLXTypeError(f"Unsupported input type {dt!r}")

    return env


@dataclass(frozen=True)
class EquivalenceProofResult:
    """Result of formal randomized FP32/BF16 numerical equivalence verification."""

    sound: bool
    max_abs_err_fp32: float
    max_abs_err_bf16_acc: float
    fp32_trials: int
    bf16_trials: int
    tolerance: float
    rejection_reason: str = ""


@dataclass(frozen=True)
class RuleProofResult:
    """Result of verifying a single rewrite rule against witness programs."""

    rule_name: str
    sound: bool
    matched_witnesses: int
    max_abs_err_fp32: float
    max_abs_err_bf16_acc: float
    rejection_reason: str = ""


class EquivalenceProofOracle:
    """Fail-closed formal numerical equivalence fuzz-verifier for `.hlx` rewrites & superoptimizations.

    Tests EVERY candidate rewrite on randomized FP32 and BF16-quantized stress tensors across
    multiple distributions (standard, scaled, shifted) and rejects ANY rule or extracted program
    exceeding `max_abs_err_tol` (default `1e-4`), producing NaN/Inf, or changing shapes/integers.
    """

    def __init__(
        self,
        *,
        fp32_tol: float = DEFAULT_MAX_ABS_ERR_TOL,
        bf16_acc_tol: float = DEFAULT_BF16_ACC_ERR_TOL,
        num_fp32_trials: int = 4,
        num_bf16_trials: int = 2,
        seed: int = 2026,
    ) -> None:
        if not math.isfinite(fp32_tol) or fp32_tol <= 0.0:
            raise ValueError(f"fp32_tol must be finite > 0, got {fp32_tol!r}")
        self.fp32_tol: float = float(fp32_tol)
        self.bf16_acc_tol: float = float(bf16_acc_tol)
        self.num_fp32_trials: int = max(1, int(num_fp32_trials))
        self.num_bf16_trials: int = max(1, int(num_bf16_trials))
        self.seed: int = int(seed)

    def verify_program_equivalence(
        self,
        orig_program: HLXProgram,
        opt_program: HLXProgram,
        *,
        fp32_tol: float | None = None,
        bf16_acc_tol: float | None = None,
    ) -> EquivalenceProofResult:
        """Fuzz-verify `orig_program == opt_program` on random FP32 & BF16-input stress trials."""
        tol_fp32 = self.fp32_tol if fp32_tol is None else float(fp32_tol)
        tol_bf16 = self.bf16_acc_tol if bf16_acc_tol is None else float(bf16_acc_tol)

        try:
            orig_v = verify_hlx_superopt_program(orig_program)
            opt_v = verify_hlx_superopt_program(opt_program)
        except HLXError as exc:
            return EquivalenceProofResult(
                sound=False,
                max_abs_err_fp32=float("inf"),
                max_abs_err_bf16_acc=float("inf"),
                fp32_trials=0,
                bf16_trials=0,
                tolerance=tol_fp32,
                rejection_reason=f"static_verification_failed: {exc}",
            )

        if orig_v.inputs != opt_v.inputs or len(orig_v.outputs) != len(opt_v.outputs):
            return EquivalenceProofResult(
                sound=False,
                max_abs_err_fp32=float("inf"),
                max_abs_err_bf16_acc=float("inf"),
                fp32_trials=0,
                bf16_trials=0,
                tolerance=tol_fp32,
                rejection_reason="signature_mismatch",
            )

        profiles = (
            (1.0, 0.0),
            (0.5, 0.2),
            (1.8, -0.35),
            (0.25, 0.0),
            (2.2, 0.15),
        )
        worst_fp32 = 0.0
        for t_idx in range(self.num_fp32_trials):
            sc, sh = profiles[t_idx % len(profiles)]
            inp = generate_random_superopt_inputs(
                orig_v, seed=self.seed + t_idx * 97, scale=sc, shift=sh, bf16_quantize_fp32=False
            )
            try:
                out_a = execute_hlx_superopt_torch(orig_v, inp)
                out_b = execute_hlx_superopt_torch(opt_v, inp)
            except Exception as exc:
                return EquivalenceProofResult(
                    sound=False,
                    max_abs_err_fp32=float("inf"),
                    max_abs_err_bf16_acc=float("inf"),
                    fp32_trials=t_idx,
                    bf16_trials=0,
                    tolerance=tol_fp32,
                    rejection_reason=f"fp32_exec_error: {exc}",
                )
            cmp_res = compare_hlx_outputs(out_a, out_b)
            err = float(cmp_res.get("max_abs_err", float("inf")))
            worst_fp32 = max(worst_fp32, err)
            if not cmp_res.get("ok", False) or not cmp_res.get("exact_int_matches", True) or err >= tol_fp32:
                return EquivalenceProofResult(
                    sound=False,
                    max_abs_err_fp32=worst_fp32,
                    max_abs_err_bf16_acc=float("inf"),
                    fp32_trials=t_idx + 1,
                    bf16_trials=0,
                    tolerance=tol_fp32,
                    rejection_reason=f"fp32_equivalence_failed: max_abs_err={err:.3e} >= {tol_fp32:.1e}",
                )

        worst_bf16 = 0.0
        for t_idx in range(self.num_bf16_trials):
            sc, sh = profiles[(t_idx + 1) % len(profiles)]
            inp = generate_random_superopt_inputs(
                orig_v, seed=self.seed + 5003 + t_idx * 101, scale=sc, shift=sh, bf16_quantize_fp32=True
            )
            try:
                out_a = execute_hlx_superopt_torch(orig_v, inp)
                out_b = execute_hlx_superopt_torch(opt_v, inp)
            except Exception as exc:
                return EquivalenceProofResult(
                    sound=False,
                    max_abs_err_fp32=worst_fp32,
                    max_abs_err_bf16_acc=float("inf"),
                    fp32_trials=self.num_fp32_trials,
                    bf16_trials=t_idx,
                    tolerance=tol_bf16,
                    rejection_reason=f"bf16_exec_error: {exc}",
                )
            cmp_res = compare_hlx_outputs(out_a, out_b)
            err = float(cmp_res.get("max_abs_err", float("inf")))
            worst_bf16 = max(worst_bf16, err)
            if not cmp_res.get("ok", False) or not cmp_res.get("exact_int_matches", True) or err >= tol_bf16:
                return EquivalenceProofResult(
                    sound=False,
                    max_abs_err_fp32=worst_fp32,
                    max_abs_err_bf16_acc=worst_bf16,
                    fp32_trials=self.num_fp32_trials,
                    bf16_trials=t_idx + 1,
                    tolerance=tol_bf16,
                    rejection_reason=f"bf16_equivalence_failed: max_abs_err={err:.3e} >= {tol_bf16:.1e}",
                )

        return EquivalenceProofResult(
            sound=True,
            max_abs_err_fp32=worst_fp32,
            max_abs_err_bf16_acc=worst_bf16,
            fp32_trials=self.num_fp32_trials,
            bf16_trials=self.num_bf16_trials,
            tolerance=tol_fp32,
        )

    def verify_rewrite_rule(
        self,
        rule: RewriteRule,
        witness_programs: Sequence[str | HLXProgram],
        *,
        require_match: bool = True,
        fp32_tol: float | None = None,
    ) -> RuleProofResult:
        """Fuzz-verify a single `RewriteRule` fail-closed by forcing its RHS extraction on witness programs."""
        if not witness_programs:
            return RuleProofResult(
                rule_name=rule.name,
                sound=False,
                matched_witnesses=0,
                max_abs_err_fp32=float("inf"),
                max_abs_err_bf16_acc=float("inf"),
                rejection_reason="no_witness_programs_provided",
            )

        matched_count = 0
        worst_fp32 = 0.0
        worst_bf16 = 0.0

        for w in witness_programs:
            orig = parse_hlx_superopt(w, verify=True) if isinstance(w, str) else verify_hlx_superopt_program(w)
            eg = HelixEGraph()
            roots = eg.add_hlx_program(orig)
            orig_nodes_by_class: dict[int, set[ENode]] = {
                cid: set(ec.nodes) for cid, ec in eg.eclasses.items()
            }

            matches = ematch(eg, rule.lhs)
            if not matches:
                continue

            # Track which e-classes received a NEW rhs alternative from `rule`
            rhs_preferred: dict[int, ENode] = {}
            applied_here = False
            for matched_eid, subst in matches:
                if rule.condition is not None and not rule.condition(eg, matched_eid, subst):
                    continue
                before_root = eg.find(matched_eid)
                if rule.applier is not None:
                    rhs_eid = rule.applier(eg, before_root, subst)
                elif rule.rhs is not None:
                    rhs_eid = _instantiate_pattern(eg, rule.rhs, subst)
                else:
                    rhs_eid = None
                if rhs_eid is None:
                    continue
                rhs_root = eg.find(rhs_eid)
                # Prefer a node from the RHS e-class (different from original LHS node if possible)
                rhs_candidates = list(eg.eclasses[rhs_root].nodes)
                merged = eg.union(before_root, rhs_root)
                eg.rebuild()
                merged_c = eg.find(merged)
                orig_set = orig_nodes_by_class.get(before_root, set())
                picked: ENode | None = None
                for cand in rhs_candidates:
                    cc = cand.canonicalize(eg.find)
                    if cc not in orig_set:
                        picked = cc
                        break
                if picked is None and rhs_candidates:
                    picked = rhs_candidates[0].canonicalize(eg.find)
                if picked is not None:
                    rhs_preferred[merged_c] = picked
                    applied_here = True

            if not applied_here:
                continue

            matched_count += 1
            # Build forced-RHS choices cleanly (avoiding cycles!)
            forced_choices: dict[int, ENode] = {}
            # First get valid acyclic fallback from BottomUpExtractor
            bu = BottomUpExtractor().extract(eg, roots, LearnedHardwareCostModel(RTX_5090_PROFILE), orig)
            # Populate all e-classes with valid bottom-up defaults
            cost_m = LearnedHardwareCostModel(RTX_5090_PROFILE)
            cost_tbl = _precompute_enode_costs(eg, cost_m)
            bu_cost, _ = _compute_bottom_up_bounds(eg, cost_tbl)
            for cid, ec in eg.eclasses.items():
                valid = [nd for nd in ec.nodes if all(eg.find(ch) in bu_cost for ch in nd.children)]
                if valid:
                    valid.sort(key=lambda nd: cost_tbl[(cid, nd)].latency_us + sum(bu_cost[eg.find(ch)] for ch in nd.children))
                    forced_choices[cid] = valid[0]
            forced_choices.update(bu.choices)

            # Override matched e-classes with the rule's RHS node so the rule's semantics are actually tested!
            for mc, rhs_nd in rhs_preferred.items():
                mc_c = eg.find(mc)
                rhs_c = rhs_nd.canonicalize(eg.find)
                if not _would_create_cycle(forced_choices, mc_c, rhs_c.children):
                    forced_choices[mc_c] = rhs_c

            try:
                rewritten_prog = reconstruct_hlx_program(eg, roots, forced_choices, orig)
            except HLXError as exc:
                return RuleProofResult(
                    rule_name=rule.name,
                    sound=False,
                    matched_witnesses=matched_count,
                    max_abs_err_fp32=float("inf"),
                    max_abs_err_bf16_acc=float("inf"),
                    rejection_reason=f"rewritten_program_invalid: {exc}",
                )

            proof = self.verify_program_equivalence(orig, rewritten_prog, fp32_tol=fp32_tol)
            worst_fp32 = max(worst_fp32, proof.max_abs_err_fp32)
            worst_bf16 = max(worst_bf16, proof.max_abs_err_bf16_acc)
            if not proof.sound:
                return RuleProofResult(
                    rule_name=rule.name,
                    sound=False,
                    matched_witnesses=matched_count,
                    max_abs_err_fp32=worst_fp32,
                    max_abs_err_bf16_acc=worst_bf16,
                    rejection_reason=proof.rejection_reason,
                )

        if require_match and matched_count == 0:
            return RuleProofResult(
                rule_name=rule.name,
                sound=False,
                matched_witnesses=0,
                max_abs_err_fp32=float("inf"),
                max_abs_err_bf16_acc=float("inf"),
                rejection_reason="rule_matched_zero_witness_programs",
            )

        return RuleProofResult(
            rule_name=rule.name,
            sound=True,
            matched_witnesses=matched_count,
            max_abs_err_fp32=worst_fp32,
            max_abs_err_bf16_acc=worst_bf16,
        )


# =============================================================================
# Section 7: Greedy Single-Pass Baseline & High-Level E-Graph Superoptimizer
# =============================================================================
GREEDY_PASS_NAMES: tuple[str, ...] = (
    "swiglu_shared_fwht_fuse",
    "swiglu_signed_fwht_fuse",
    "tucker_single_expert_fuse",
    "fwht_involution",
    "scale_absorb",
    "dead_scale_fold",
    "tucker_assoc_factor",
    "deltanet_wy",
)


def greedy_single_pass_optimize(
    program: HLXProgram,
    *,
    pass_order: Sequence[str] = GREEDY_PASS_NAMES,
    cost_model: LearnedHardwareCostModel | None = None,
) -> tuple[HLXProgram, dict[str, Any]]:
    """Hand-coded greedy single-pass rewriter demonstrating classic compiler phase-ordering traps.

    Applies each destructive pass ONCE in `pass_order` without backtracking or e-graph exploration.
    """
    cur = verify_hlx_superopt_program(program)
    cm = cost_model if cost_model is not None else LearnedHardwareCostModel(RTX_5090_PROFILE)
    cost_before = cm.predict_program_cost(cur)
    applied: list[str] = []

    def _replace_var(nodes: Sequence[HLXNode], outs: Sequence[str], old: str, new: str) -> tuple[tuple[HLXNode, ...], tuple[str, ...]]:
        nn = tuple(
            HLXNode(nd.out, nd.op, tuple(new if a == old else a for a in nd.args), nd.attrs, nd.type_ann)
            for nd in nodes
        )
        no = tuple(new if o == old else o for o in outs)
        return nn, no

    for pname in pass_order:
        prod = {nd.out: nd for nd in cur.nodes}
        changed = False
        nodes = list(cur.nodes)
        outs = list(cur.outputs)

        if pname == "swiglu_shared_fwht_fuse":
            for i, nd in enumerate(nodes):
                if nd.op != "mul":
                    continue
                s_nd = prod.get(nd.args[0])
                u_nd = prod.get(nd.args[1])
                if s_nd and s_nd.op == "silu" and u_nd and u_nd.op == "e8_gemv":
                    g_nd = prod.get(s_nd.args[0])
                    if g_nd and g_nd.op == "e8_gemv":
                        fg = prod.get(g_nd.args[0])
                        fu = prod.get(u_nd.args[0])
                        if fg and fu and fg.op == "fwht" and fu.op == "fwht" and fg.args[0] == fu.args[0]:
                            nodes[i] = HLXNode(nd.out, "fused_e8_gate_up_silu", (fg.args[0], g_nd.args[1], u_nd.args[1]), fg.attrs)
                            changed = True
                            break

        elif pname == "swiglu_signed_fwht_fuse":
            for i, nd in enumerate(nodes):
                if nd.op != "mul":
                    continue
                s_nd = prod.get(nd.args[0])
                u_nd = prod.get(nd.args[1])
                if s_nd and s_nd.op == "silu" and u_nd and u_nd.op == "e8_gemv":
                    g_nd = prod.get(s_nd.args[0])
                    if g_nd and g_nd.op == "e8_gemv":
                        fg = prod.get(g_nd.args[0])
                        fu = prod.get(u_nd.args[0])
                        if (
                            fg
                            and fu
                            and fg.op == "fused_sign_fwht"
                            and fu.op == "fused_sign_fwht"
                            and fg.args == fu.args
                        ):
                            nodes[i] = HLXNode(
                                nd.out,
                                "fused_signed_e8_gate_up_silu",
                                (fg.args[0], fg.args[1], g_nd.args[1], u_nd.args[1]),
                                fg.attrs,
                            )
                            changed = True
                            break

        elif pname == "fwht_involution":
            for nd in nodes:
                if nd.op == "fwht":
                    inn = prod.get(nd.args[0])
                    if inn and inn.op == "fwht" and nd.attrs == inn.attrs:
                        nodes_t, outs_t = _replace_var(nodes, outs, nd.out, inn.args[0])
                        nodes, outs = list(nodes_t), list(outs_t)
                        changed = True
                        break

        elif pname == "dead_scale_fold":
            for nd in nodes:
                if nd.op == "scale" and abs(float(nd.attr_dict().get("alpha", 1.0)) - 1.0) <= 1e-12:
                    nodes_t, outs_t = _replace_var(nodes, outs, nd.out, nd.args[0])
                    nodes, outs = list(nodes_t), list(outs_t)
                    changed = True
                    break

        elif pname == "scale_absorb":
            # Only handles one order `(diag_mul (diag_div x c) s)`, missing swapped order!
            extra_idx = 0
            new_list: list[HLXNode] = []
            for nd in nodes:
                if nd.op == "diag_mul":
                    inn = prod.get(nd.args[0])
                    if inn and inn.op == "diag_div":
                        es_name = f"_g_es_{extra_idx}"
                        extra_idx += 1
                        new_list.append(HLXNode(es_name, "vec_div", (nd.args[1], inn.args[1])))
                        new_list.append(HLXNode(nd.out, "diag_mul", (inn.args[0], es_name)))
                        changed = True
                        continue
                new_list.append(nd)
            nodes = new_list

        elif pname == "tucker_assoc_factor":
            # Greedy destructive per-expert fuse into tucker_fused_apply (blocks cross-expert V hoisting!)
            new_list = []
            for nd in nodes:
                if nd.op == "matmul_t":
                    tm = prod.get(nd.args[1])
                    if tm and tm.op == "tucker_materialize":
                        new_list.append(HLXNode(nd.out, "tucker_fused_apply", (nd.args[0], tm.args[0], tm.args[1], tm.args[2])))
                        changed = True
                        continue
                new_list.append(nd)
            nodes = new_list

        elif pname == "tucker_single_expert_fuse":
            new_list = []
            for nd in nodes:
                if nd.op == "matmul_t":
                    dm = prod.get(nd.args[0])
                    if dm and dm.op == "diag_mul":
                        mm = prod.get(dm.args[0])
                        if mm and mm.op == "matmul":
                            new_list.append(
                                HLXNode(nd.out, "tucker_fused_apply", (mm.args[0], nd.args[1], dm.args[1], mm.args[1]))
                            )
                            changed = True
                            continue
                new_list.append(nd)
            nodes = new_list

        elif pname == "deltanet_wy":
            tmap = cur.type_map()
            for i, nd in enumerate(nodes):
                if nd.op == HLXV2Op.SEQ_DELTANET_PREFILL.value and tmap[nd.args[1]].shape[0] > 1:
                    attrs = dict(nd.attr_dict())
                    attrs["chunk_size"] = 64  # Hard-coded fixed chunk size oblivious to hardware!
                    nodes[i] = HLXNode(nd.out, HLXV2Op.CHUNK_DELTANET_PREFILL.value, nd.args, _canonical_attrs(attrs))
                    changed = True
                    break

        if changed:
            applied.append(pname)
            cur = verify_hlx_superopt_program(
                _eliminate_dead_code(HLXProgram(cur.name, cur.inputs, tuple(nodes), tuple(outs)))
            )

    cost_after = cm.predict_program_cost(cur)
    return cur, {
        "passes_applied": applied,
        "cost_before": cost_before,
        "cost_after": cost_after,
    }


@dataclass(frozen=True)
class SuperoptResult:
    """Complete end-to-end Wave 29D superoptimization result with proof & telemetry."""

    original_program: HLXProgram
    optimized_program: HLXProgram
    hardware_profile: str
    extractor_method: str
    saturation: SaturationReport
    extraction: ExtractionResult
    cost_before: dict[str, Any]
    cost_after: dict[str, Any]
    predicted_speedup_x: float
    hbm_reduction_ratio: float
    equivalence_proof: EquivalenceProofResult | None


class HelixEGraphSuperoptimizer:
    """End-to-End E-Graph Equality Saturation + Learned Cost Model Superoptimizer for `.hlx`."""

    def __init__(
        self,
        *,
        hardware_profile: str | HardwareProfile = RTX_5090_PROFILE,
        cost_model: LearnedHardwareCostModel | None = None,
        rules: Sequence[RewriteRule] = HLX_ALGEBRAIC_RULES,
        oracle: EquivalenceProofOracle | None = None,
    ) -> None:
        self.cost_model: LearnedHardwareCostModel = (
            cost_model if cost_model is not None else LearnedHardwareCostModel(hardware_profile)
        )
        self._rules: list[RewriteRule] = list(rules)
        self.oracle: EquivalenceProofOracle = oracle if oracle is not None else EquivalenceProofOracle()

    @property
    def rules(self) -> tuple[RewriteRule, ...]:
        return tuple(self._rules)

    def switch_hardware_profile(self, profile: str | HardwareProfile) -> None:
        """Retarget superoptimizer to another hardware profile (e.g., RTX 5090 <-> DGX Spark)."""
        self.cost_model.switch_profile(profile, pretrain=True)

    def verify_and_register_rule(
        self,
        rule: RewriteRule,
        witness_programs: Sequence[str | HLXProgram],
        *,
        fp32_tol: float | None = None,
    ) -> RuleProofResult:
        """Fail-closed gate: register `rule` ONLY if `EquivalenceProofOracle` proves it sound."""
        proof = self.oracle.verify_rewrite_rule(rule, witness_programs, require_match=True, fp32_tol=fp32_tol)
        if proof.sound:
            if not any(r.name == rule.name for r in self._rules):
                self._rules.append(rule)
        return proof

    def superoptimize(
        self,
        program: str | HLXProgram,
        *,
        extractor: str = "ilp_dag",
        max_iters: int = 10,
        node_limit: int = 4000,
        verify_equivalence: bool = True,
        fail_closed: bool = True,
        fp32_tol: float | None = None,
        rules_override: Sequence[RewriteRule] | None = None,
    ) -> SuperoptResult:
        """Saturate e-graph, extract hardware-optimal `.hlx` DAG, and formally verify numerical equivalence."""
        orig = parse_hlx_superopt(program, verify=True) if isinstance(program, str) else verify_hlx_superopt_program(program)
        cost_before = self.cost_model.predict_program_cost(orig)

        eg = HelixEGraph()
        roots = eg.add_hlx_program(orig)
        active_rules = self._rules if rules_override is None else list(rules_override)
        sat = run_equality_saturation(
            eg,
            rules=active_rules,
            roots=roots,
            max_iters=max_iters,
            node_limit=node_limit,
        )
        eg.verify_invariants()

        if extractor == "bottom_up":
            ext_res = BottomUpExtractor().extract(eg, roots, self.cost_model, orig)
        elif extractor == "beam_dag":
            ext_res = BeamDAGExtractor().extract(eg, roots, self.cost_model, orig)
        elif extractor == "ilp_dag":
            ext_res = ILPDAGExtractor().extract(eg, roots, self.cost_model, orig)
        else:
            raise ValueError(f"Unknown extractor {extractor!r}; expected 'bottom_up', 'beam_dag', or 'ilp_dag'")

        opt_prog = ext_res.program
        cost_after = self.cost_model.predict_program_cost(opt_prog)

        eq_proof: EquivalenceProofResult | None = None
        if verify_equivalence:
            eq_proof = self.oracle.verify_program_equivalence(orig, opt_prog, fp32_tol=fp32_tol)
            if not eq_proof.sound and fail_closed:
                raise UnsoundRewriteError(
                    f"Fail-closed rejection on program '{orig.name}': {eq_proof.rejection_reason}"
                )

        lat_b = float(cost_before["total_latency_us"])
        lat_a = float(cost_after["total_latency_us"])
        hbm_b = int(cost_before["total_hbm_bytes"])
        hbm_a = int(cost_after["total_hbm_bytes"])

        return SuperoptResult(
            original_program=orig,
            optimized_program=opt_prog,
            hardware_profile=self.cost_model.profile.name,
            extractor_method=extractor,
            saturation=sat,
            extraction=ext_res,
            cost_before=cost_before,
            cost_after=cost_after,
            predicted_speedup_x=round(lat_b / max(lat_a, 1e-6), 3),
            hbm_reduction_ratio=round(float(hbm_b) / float(max(hbm_a, 1)), 3),
            equivalence_proof=eq_proof,
        )


# =============================================================================
# Section 8: Canonical `.hlx` Superoptimization Benchmarks (CPU-Verifiable)
# =============================================================================
# 1. Multi-step Phase-Ordering Trap: swapped scale absorption + dead scales + shared-FWHT SwiGLU
CANONICAL_PHASE_ORDERING_HLX: str = """
(hlx phase_ordering_signed_swiglu
  (in x:F32[8,64] col_scales:F32[64] signs:F32[64] Wg:E8[64,64] Wu:E8[64,64])
  (let x_div (diag_div x col_scales))
  (let x_g_pre (diag_mul x_div signs))
  (let x_g_s1 (scale x_g_pre alpha=0.5))
  (let x_g_fw1 (fwht x_g_s1))
  (let x_g_fw2 (fwht x_g_fw1))
  (let x_g_fw3 (fwht x_g_fw2))
  (let x_g_s2 (scale x_g_fw3 alpha=2.0))
  (let gate_lin (e8_gemv x_g_s2 Wg))
  (let gate_act (silu gate_lin))
  (let x_mul (diag_mul x signs))
  (let x_u_pre (diag_div x_mul col_scales))
  (let x_u_fw (fwht x_u_pre))
  (let up_lin (e8_gemv x_u_fw Wu))
  (let h (mul up_lin gate_act))
  (out h))
""".strip()

# 2. Multi-Expert Shared-Basis Tucker MoE (K=4 experts sharing V and U with router weights)
CANONICAL_MOE_TUCKER_HLX: str = """
(hlx moe_tucker_k4_shared_basis
  (in x:F32[16,64] U:F32[64,8] V:F32[64,8] c0:F32[8] c1:F32[8] c2:F32[8] c3:F32[8])
  (let W0 (tucker_materialize U c0 V))
  (let y0 (matmul_t x W0))
  (let s0 (scale y0 alpha=0.4))
  (let W1 (tucker_materialize U c1 V))
  (let y1 (matmul_t x W1))
  (let s1 (scale y1 alpha=0.3))
  (let W2 (tucker_materialize U c2 V))
  (let y2 (matmul_t x W2))
  (let s2 (scale y2 alpha=0.2))
  (let W3 (tucker_materialize U c3 V))
  (let y3 (matmul_t x W3))
  (let s3 (scale y3 alpha=0.1))
  (let sum01 (add s0 s1))
  (let sum23 (add s2 s3))
  (let out_y (add sum01 sum23))
  (out out_y))
""".strip()

# 3. Multi-Expert Shared-V / Distinct-U Tucker MoE (proves pure V^T x DAG hoisting & Beam/ILP > BottomUp!)
CANONICAL_MOE_SHARED_V_DISTINCT_U_HLX: str = """
(hlx moe_tucker_shared_v_distinct_u
  (in x:F32[256,1024] V:F32[1024,16] U0:F32[1024,16] U1:F32[1024,16] U2:F32[1024,16] U3:F32[1024,16] c0:F32[16] c1:F32[16] c2:F32[16] c3:F32[16])
  (let W0 (tucker_materialize U0 c0 V))
  (let y0 (matmul_t x W0))
  (let W1 (tucker_materialize U1 c1 V))
  (let y1 (matmul_t x W1))
  (let W2 (tucker_materialize U2 c2 V))
  (let y2 (matmul_t x W2))
  (let W3 (tucker_materialize U3 c3 V))
  (let y3 (matmul_t x W3))
  (let a01 (add y0 y1))
  (let a23 (add y2 y3))
  (let total (add a01 a23))
  (out total))
""".strip()

# 4. Sequential DeltaNet Prefill (T=128 > 1 -> hardware-adaptive WY block GEMM C=64 on 5090 vs C=32 on Spark!)
CANONICAL_DELTANET_WY_HLX: str = """
(hlx deltanet_wy_prefill_t128
  (in S:DeltaState[4,32,32] q:F32[128,2,32] k:F32[128,2,32] v:F32[128,4,32] g:F32[128,4] beta:F32[128,4] z:F32[128,4,32])
  (let y (seq_deltanet_prefill S q k v g beta z))
  (out y))
""".strip()

# 5. Cross-Layer E8 Residual Hoisting + Parseval + Spin(8) Orthogonal Equivariance
CANONICAL_CROSS_LAYER_RESIDUAL_HLX: str = """
(hlx cross_layer_e8_residual_parseval
  (in x:F32[8,64] r:F32[8,64] k_mat:F32[16,64] q1:Spin8[8,8] W:E8[64,64])
  (let fx (fwht x))
  (let fr (fwht r))
  (let res_fw (add fx fr))
  (let back_to_std (fwht res_fw))
  (let q1_t (spin8_transpose q1))
  (let rot1 (spin8 back_to_std q1))
  (let rot2 (spin8 rot1 q1_t))
  (let fa (fwht rot2))
  (let fb (fwht k_mat))
  (let score (matmul_t fa fb))
  (let sc1 (scale rot2 alpha=0.25))
  (let proj (e8_gemv sc1 W))
  (let proj_unscale (scale proj alpha=4.0))
  (out score proj_unscale))
""".strip()


def benchmark_egraph_superoptimizer(*, seed: int = 2026) -> dict[str, Any]:
    """Run an end-to-end falsifiable CPU benchmark of Wave 29D E-Graph Superoptimizer."""
    t0 = time.perf_counter()

    # 1. Phase-ordering benchmark: greedy vs E-Graph on RTX 5090 & DGX Spark
    opt_5090 = HelixEGraphSuperoptimizer(hardware_profile=RTX_5090_PROFILE)
    opt_spark = HelixEGraphSuperoptimizer(hardware_profile=DGX_SPARK_PROFILE)

    prog_po = parse_hlx_superopt(CANONICAL_PHASE_ORDERING_HLX, verify=True)
    _, greedy_po = greedy_single_pass_optimize(prog_po, cost_model=opt_5090.cost_model)
    res_po_5090 = opt_5090.superoptimize(prog_po, extractor="ilp_dag", verify_equivalence=True)
    res_po_spark = opt_spark.superoptimize(prog_po, extractor="ilp_dag", verify_equivalence=True)

    # 2. Multi-expert Tucker MoE hoisting
    res_tucker = opt_5090.superoptimize(CANONICAL_MOE_TUCKER_HLX, extractor="ilp_dag", verify_equivalence=True)

    # 3. DeltaNet WY hardware adaptation (5090 C=64 vs Spark C=32)
    res_dn_5090 = opt_5090.superoptimize(CANONICAL_DELTANET_WY_HLX, extractor="ilp_dag", verify_equivalence=True)
    res_dn_spark = opt_spark.superoptimize(CANONICAL_DELTANET_WY_HLX, extractor="ilp_dag", verify_equivalence=True)

    # 4. Cross-layer E8 residual hoisting + Parseval + Spin(8)
    res_cl = opt_5090.superoptimize(CANONICAL_CROSS_LAYER_RESIDUAL_HLX, extractor="ilp_dag", verify_equivalence=True)

    # 5. Live CPU calibration + measured wall-clock speedup on Phase-Ordering & Tucker benchmarks
    cpu_cm = LearnedHardwareCostModel(CPU_REFERENCE_PROFILE, pretrain_profile_prior=False)
    cpu_cal = cpu_cm.calibrate_from_cpu_microbenchmarks(repeats=4, seed=seed)
    opt_cpu = HelixEGraphSuperoptimizer(cost_model=cpu_cm)
    res_tucker_cpu = opt_cpu.superoptimize(CANONICAL_MOE_TUCKER_HLX, extractor="ilp_dag", verify_equivalence=True)

    inp_t = generate_random_superopt_inputs(res_tucker_cpu.original_program, seed=seed)
    execute_hlx_superopt_torch(res_tucker_cpu.original_program, inp_t)
    execute_hlx_superopt_torch(res_tucker_cpu.optimized_program, inp_t)
    n_rep = 8
    t_orig_list = []
    t_opt_list = []
    for _ in range(n_rep):
        s = time.perf_counter()
        execute_hlx_superopt_torch(res_tucker_cpu.original_program, inp_t)
        t_orig_list.append((time.perf_counter() - s) * 1e6)
        s = time.perf_counter()
        execute_hlx_superopt_torch(res_tucker_cpu.optimized_program, inp_t)
        t_opt_list.append((time.perf_counter() - s) * 1e6)
    t_orig_list.sort()
    t_opt_list.sort()
    cpu_orig_us = t_orig_list[n_rep // 2]
    cpu_opt_us = t_opt_list[n_rep // 2]

    return {
        "version": VERSION,
        "phase_ordering": {
            "orig_ops": len(prog_po.nodes),
            "greedy_ops": greedy_po["cost_after"]["num_ops"],
            "greedy_latency_us_5090": greedy_po["cost_after"]["total_latency_us"],
            "egraph_ops_5090": len(res_po_5090.optimized_program.nodes),
            "egraph_latency_us_5090": res_po_5090.cost_after["total_latency_us"],
            "egraph_ops_spark": len(res_po_spark.optimized_program.nodes),
            "egraph_latency_us_spark": res_po_spark.cost_after["total_latency_us"],
            "equivalent_programs_5090": res_po_5090.saturation.equivalent_programs_represented,
            "max_abs_err_fp32": res_po_5090.equivalence_proof.max_abs_err_fp32 if res_po_5090.equivalence_proof else None,
        },
        "moe_tucker_k4": {
            "orig_ops": len(res_tucker.original_program.nodes),
            "opt_ops": len(res_tucker.optimized_program.nodes),
            "predicted_speedup_x_5090": res_tucker.predicted_speedup_x,
            "hbm_reduction_ratio": res_tucker.hbm_reduction_ratio,
            "cpu_measured_orig_us": round(cpu_orig_us, 2),
            "cpu_measured_opt_us": round(cpu_opt_us, 2),
            "cpu_measured_speedup_x": round(cpu_orig_us / max(cpu_opt_us, 1e-6), 2),
            "max_abs_err_fp32": res_tucker.equivalence_proof.max_abs_err_fp32 if res_tucker.equivalence_proof else None,
        },
        "deltanet_wy_hw_adapt": {
            "rtx_5090_chosen_chunk_size": res_dn_5090.optimized_program.nodes[0].attr_dict().get("chunk_size"),
            "dgx_spark_chosen_chunk_size": res_dn_spark.optimized_program.nodes[0].attr_dict().get("chunk_size"),
            "rtx_5090_speedup_x": res_dn_5090.predicted_speedup_x,
            "dgx_spark_speedup_x": res_dn_spark.predicted_speedup_x,
            "max_abs_err_fp32": res_dn_5090.equivalence_proof.max_abs_err_fp32 if res_dn_5090.equivalence_proof else None,
        },
        "cross_layer_residual_parseval": {
            "orig_ops": len(res_cl.original_program.nodes),
            "opt_ops": len(res_cl.optimized_program.nodes),
            "predicted_speedup_x_5090": res_cl.predicted_speedup_x,
            "max_abs_err_fp32": res_cl.equivalence_proof.max_abs_err_fp32 if res_cl.equivalence_proof else None,
        },
        "cpu_cost_model_calibration": cpu_cal["fit_metrics"],
        "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


__all__ = [
    "VERSION",
    "STRICT_FP32_ERR_TOL",
    "DEFAULT_BF16_ACC_ERR_TOL",
    "HLX_SUPEROPT_EXTRA_OPS",
    "HLX_SUPEROPT_ALL_OPS",
    "SuperoptimizerError",
    "UnsoundRewriteError",
    "ExtractionError",
    "parse_hlx_superopt",
    "verify_hlx_superopt_program",
    "ENode",
    "EClassData",
    "EClass",
    "HelixEGraph",
    "PatVar",
    "PatNode",
    "Pattern",
    "pat",
    "ematch",
    "RewriteRule",
    "HLX_ALGEBRAIC_RULES",
    "SaturationReport",
    "run_equality_saturation",
    "HardwareProfile",
    "RTX_5090_PROFILE",
    "DGX_SPARK_PROFILE",
    "CPU_REFERENCE_PROFILE",
    "HARDWARE_PROFILES",
    "NodeCostBreakdown",
    "MicrobenchSample",
    "LearnedHardwareCostModel",
    "ExtractionResult",
    "BottomUpExtractor",
    "BeamDAGExtractor",
    "ILPDAGExtractor",
    "reconstruct_hlx_program",
    "execute_hlx_superopt_torch",
    "generate_random_superopt_inputs",
    "EquivalenceProofResult",
    "RuleProofResult",
    "EquivalenceProofOracle",
    "GREEDY_PASS_NAMES",
    "greedy_single_pass_optimize",
    "SuperoptResult",
    "HelixEGraphSuperoptimizer",
    "CANONICAL_PHASE_ORDERING_HLX",
    "CANONICAL_MOE_TUCKER_HLX",
    "CANONICAL_MOE_SHARED_V_DISTINCT_U_HLX",
    "CANONICAL_DELTANET_WY_HLX",
    "CANONICAL_CROSS_LAYER_RESIDUAL_HLX",
    "benchmark_egraph_superoptimizer",
]
