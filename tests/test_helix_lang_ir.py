"""Rigorous CPU-verified pytest suite for Wave 25B: `HELIX-Lang` (`.hlx`) Compiler & Optimizer.

Covers every deliverable on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - Lazy `torch` / `triton` import check (pure-Python parser, formatter, CRC32 bytecode,
    static verifier, cost model, 6-pass optimizer, Python-AST auto-lifter, and PTX 8.7 emitter
    execute with ZERO `torch`/`triton` imports)
  - All 10 first-class lattice-algebraic types (`E8`, `Spin8`, `TANS`, `NVFP4`, `DeltaState`,
    `WaveletKV`, `U64Mask`, `F32`, `BF16`, `I32`) parse, verify, round-trip, and execute cleanly
  - `HLXB` CRC32 binary bytecode (`0`-drift round-trip, `>= 4x` density vs Python, fail-closed
    corruption / bad magic / truncation rejection)
  - Static type, shape, multiple-of-8 `E8`/`Spin8` geometry, undefined SSA, and cycle checks
  - All 6 provably exact algebraic & hardware rewrite passes individually AND stacked end-to-end
    with `< 1e-4` PyTorch numerical parity & `>= 4x` HBM reduction
  - Blackwell PTX 8.7 (`sm_120a` & `sm_121a`) codegen validated via Wave 19B `validate_ptx_snippet`
    incorporating `lop3.b32`, `prmt.b32`, `mul.rn.f16x2`, and `shfl.sync.idx.b32` with `0` SMEM
  - Familiar Python-AST -> `.hlx` auto-lifter (`lift_python_to_hlx`) with full optimization parity
    and fail-closed AST security rejections
  - Verified self-evolving rewrite rule registry (`HLXRuleEvolutionEngine`): promotes valid exact
    cost-reducing rules and rejects wrong, oscillating, cost-increasing, unsafe, & non-code rules
  - Strict LF (`\n`, zero `\r`) and zero unregistered `HELIX_*` tokens across all new files.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.blackwell_ptx_microkernels import (
    BLACKWELL_PTX_TARGETS,
    validate_ptx_snippet,
)
from qwen_learning.helix_lang_ir import (
    BUILTIN_PASS_NAMES,
    CANONICAL_DECODE_BLOCK_HLX,
    DEFAULT_MAX_ABS_ERR_TOL,
    HLXB_MAGIC,
    HLXNode,
    HLXParam,
    HLXProgram,
    HLXRuleEvolutionEngine,
    HLXSyntaxError,
    HLXType,
    HLXTypeError,
    HLX_TYPES,
    REFERENCE_PYTHON_DECODE_BLOCK,
    benchmark_helix_lang_compiler,
    compare_hlx_outputs,
    decode_hlx_bytecode,
    emit_hlx_blackwell_ptx,
    encode_hlx_bytecode,
    estimate_hlx_program_cost,
    execute_hlx_torch,
    format_hlx,
    generate_random_hlx_inputs,
    lift_python_to_hlx,
    make_random_e8_weight,
    make_spin8_rotor,
    measure_hlx_density,
    optimize_hlx_program,
    pack_hlx_tans_weight,
    parse_hlx,
    verify_hlx_program,
)


def _replace_uses_helper(
    prog: HLXProgram,
    old_var: str,
    new_var: str,
) -> HLXProgram:
    nodes = tuple(
        HLXNode(
            out=nd.out,
            op=nd.op,
            args=tuple(new_var if a == old_var else a for a in nd.args),
            attrs=nd.attrs,
            type_ann=nd.type_ann,
        )
        for nd in prog.nodes
    )
    outs = tuple(new_var if o == old_var else o for o in prog.outputs)
    return HLXProgram(name=prog.name, inputs=prog.inputs, nodes=nodes, outputs=outs)


# =============================================================================
# 1. Lazy Import Guarantee (Zero torch / triton in pure-Python compiler)
# =============================================================================
def test_lazy_torch_and_triton_import_zero_overhead() -> None:
    """Parser, formatter, verifier, bytecode, optimizer, lifter, & PTX emitter MUST NOT import torch/triton."""
    repo_root = Path(__file__).resolve().parents[1]
    code = "\n".join(
        [
            "import sys",
            "import qwen_learning.helix_lang_ir as m",
            "assert 'torch' not in sys.modules, 'torch imported eagerly'",
            "assert 'triton' not in sys.modules, 'triton imported eagerly'",
            "p = m.verify_hlx_program(m.parse_hlx(m.CANONICAL_DECODE_BLOCK_HLX))",
            "txt = m.format_hlx(p)",
            "assert m.format_hlx(m.parse_hlx(txt)) == txt",
            "bc = m.encode_hlx_bytecode(p)",
            "assert m.format_hlx(m.decode_hlx_bytecode(bc)) == txt",
            "opt, rep = m.optimize_hlx_program(p)",
            "assert all(rep['pass_counts'][k] >= 1 for k in m.BUILTIN_PASS_NAMES)",
            "assert rep['hbm_reduction_ratio'] >= 4.0",
            "dens = m.measure_hlx_density(opt, m.REFERENCE_PYTHON_DECODE_BLOCK)",
            "assert dens['hlxb_byte_density_vs_python'] >= 4.0",
            "lifted = m.lift_python_to_hlx('y = rmsnorm(x, w)\\ny = fwht(y)\\nq = nvfp4_quant(y)')",
            "lopt, lrep = m.optimize_hlx_program(lifted)",
            "assert lopt.nodes[0].op == 'fused_rmsnorm_fwht_nvfp4'",
            "for tgt in ('sm_120a', 'sm_121a'):",
            "    ptx, v = m.emit_hlx_blackwell_ptx(opt, target=tgt, validate=True)",
            "    assert v['valid'] and v['smem_load_instructions'] == 0 and v['smem_store_instructions'] == 0",
            "assert 'torch' not in sys.modules, 'pure-Python compiler pipeline imported torch'",
            "assert 'triton' not in sys.modules, 'pure-Python compiler pipeline imported triton'",
            "print('LAZY_HLX_OK')",
        ]
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_HLX_OK" in proc.stdout


# =============================================================================
# 2. Grammar, All 10 First-Class Lattice Types, Formatting & CRC32 Bytecode
# =============================================================================
def test_all_10_first_class_lattice_types_parse_verify_roundtrip_and_execute() -> None:
    """All 10 lattice-algebraic types parse, verify, round-trip through text & HLXB, and execute."""
    assert set(HLX_TYPES) == {
        "E8",
        "Spin8",
        "TANS",
        "NVFP4",
        "DeltaState",
        "WaveletKV",
        "U64Mask",
        "F32",
        "BF16",
        "I32",
    }

    src = """
    ; Exercise every single one of the 10 first-class lattice-algebraic types
    (hlx all_ten_types
      (in
        x:F32[2,32]
        xb:BF16[2,32]
        w:F32[32]
        q:Spin8[8,8]
        We:E8[32,32]
        Ts:TANS[32,32]
        np4:NVFP4[2,32]
        ds:DeltaState[2,16,16]
        dk:F32[2,16]
        dv:F32[2,16]
        db:F32[2]
        tq:F32[4,8,32]
        kv:WaveletKV[2,16,32]
        msk:U64Mask[8]
        idx_in:I32[2])
      (let xr (spin8 x q))
      (let xn (rmsnorm xr w eps=1e-5))
      (let xq (nvfp4_quant xn))
      (let xd (nvfp4_dequant np4))
      (let ya (e8_gemv xd We))
      (let yb (e8_gemv xb (tans_decode Ts)))
      (let yc (add ya yb))
      (let tok (argmax yc))
      (let ds1 (delta_step ds dk dv db))
      (let attn (tree_attn_e8kv tq kv msk))
      (out xq tok ds1 attn idx_in))
    """
    prog = verify_hlx_program(parse_hlx(src))
    tmap = prog.type_map()
    assert tmap["xq"] == HLXType("NVFP4", (2, 32))
    assert tmap["tok"] == HLXType("I32", (2,))
    assert tmap["ds1"] == HLXType("DeltaState", (2, 16, 16))
    assert tmap["attn"] == HLXType("F32", (4, 8, 32))
    assert tmap["idx_in"] == HLXType("I32", (2,))

    # Canonical text round-trip (`0` drift)
    fmt = format_hlx(prog)
    assert format_hlx(verify_hlx_program(parse_hlx(fmt))) == fmt
    compact = format_hlx(prog, compact=True)
    assert format_hlx(verify_hlx_program(parse_hlx(compact))) == fmt

    # Binary HLXB round-trip (`0` drift)
    blob = encode_hlx_bytecode(prog)
    assert blob[:4] == HLXB_MAGIC
    decoded = decode_hlx_bytecode(blob)
    assert format_hlx(decoded) == fmt

    # Live CPU execution of all 10 types
    inputs = generate_random_hlx_inputs(prog, seed=101, device="cpu")
    outs = execute_hlx_torch(prog, inputs)
    assert len(outs) == 5
    assert outs[0].orig_shape == (2, 32)
    assert outs[1].dtype == torch.int32 and tuple(outs[1].shape) == (2,)
    assert tuple(outs[2].shape) == (2, 16, 16)
    assert tuple(outs[3].shape) == (4, 8, 32)
    assert torch.equal(outs[4], inputs["idx_in"])


def test_hlxb_bytecode_crc32_corruption_and_density_ge_4x() -> None:
    """`HLXB` bytecode achieves >= 4x density vs Python and fails closed on any corruption."""
    prog = verify_hlx_program(parse_hlx(CANONICAL_DECODE_BLOCK_HLX))
    opt, _ = optimize_hlx_program(prog)

    dens_unopt = measure_hlx_density(prog, REFERENCE_PYTHON_DECODE_BLOCK)
    dens_opt = measure_hlx_density(opt, REFERENCE_PYTHON_DECODE_BLOCK)
    assert dens_unopt["hlxb_byte_density_vs_python"] >= 4.0
    assert dens_opt["hlxb_byte_density_vs_python"] >= 4.0

    blob = encode_hlx_bytecode(opt)
    assert blob[:4] == HLXB_MAGIC
    assert format_hlx(decode_hlx_bytecode(blob)) == format_hlx(opt)

    # Single-bit flip anywhere in payload or CRC trailer MUST raise HLXSyntaxError
    for pos in (0, 4, len(blob) // 2, len(blob) - 1):
        tampered = bytearray(blob)
        tampered[pos] ^= 0x01
        with pytest.raises(HLXSyntaxError):
            decode_hlx_bytecode(bytes(tampered))

    # Bad magic, truncated buffer, and trailing bytes rejected fail-closed
    with pytest.raises(HLXSyntaxError):
        decode_hlx_bytecode(b"NOPE" + blob[4:])
    with pytest.raises(HLXSyntaxError):
        decode_hlx_bytecode(blob[:8])
    with pytest.raises(HLXSyntaxError):
        decode_hlx_bytecode(blob + b"\x00")


# =============================================================================
# 3. Static Type, Shape, Lattice-Geometry, SSA & Cycle Fail-Closed Verifier
# =============================================================================
@pytest.mark.parametrize(
    "bad_src",
    [
        # Non-multiple-of-8 E8 dims
        "(hlx b1 (in x:F32[4,12] W:E8[16,12]) (let y (e8_gemv x W)) (out y))",
        "(hlx b2 (in x:F32[4,10] W:E8[8,10]) (let y (e8_gemv x W)) (out y))",
        # Non-multiple-of-8 Spin8 dims & invalid Spin8 shapes
        "(hlx b3 (in x:F32[4,16] q:Spin8[7,7]) (let y (spin8 x q)) (out y))",
        "(hlx b4 (in x:F32[4,16] q:Spin8[6,8]) (let y (spin8 x q)) (out y))",
        "(hlx b5 (in x:F32[4,16] q:Spin8[12]) (let y (spin8 x q)) (out y))",
        "(hlx b6 (in x:F32[4,12] q:Spin8[8,8]) (let y (spin8 x q)) (out y))",
        # Mismatched tensor dimensions
        "(hlx b7 (in x:F32[4,16] W:E8[32,24]) (let y (e8_gemv x W)) (out y))",
        "(hlx b8 (in x:F32[4,16] w:F32[32]) (let y (rmsnorm x w)) (out y))",
        "(hlx b9 (in a:F32[4,16] b:F32[4,32]) (let y (mul a b)) (out y))",
        "(hlx b10 (in x:F32[4,16] Wg:E8[32,16] Wu:E8[24,16]) (let y (fused_e8_gate_up_silu x Wg Wu)) (out y))",
        # Block-16 NVFP4 violation, TANS non-mult-8, U64Mask > 64, DeltaState non-mult-8
        "(hlx b11 (in x:F32[4,24]) (let y (nvfp4_quant x)) (out y))",
        "(hlx b12 (in s:TANS[16,12]) (let y (tans_decode s)) (out y))",
        "(hlx b13 (in m:U64Mask[65]) (out m))",
        "(hlx b14 (in s:DeltaState[2,12,16]) (out s))",
        # Invalid types
        "(hlx b15 (in x:FP99[4,16]) (let y (fwht x)) (out y))",
        "(hlx b16 (in x:BogusType[8]) (out x))",
        # Undefined SSA values
        "(hlx b17 (in x:F32[4,16]) (let y (fwht ghost_var)) (out y))",
        "(hlx b18 (in x:F32[4,16]) (let y (fwht x)) (out missing_out))",
        # Cyclic dataflow graphs (self-loop, 2-cycle, 3-cycle)
        "(hlx b19 (in x:F32[4,16]) (let a (fwht a)) (out a))",
        "(hlx b20 (in x:F32[4,16]) (let a (fwht b)) (let b (fwht a)) (out a))",
        "(hlx b21 (in x:F32[4,16]) (let a (fwht c)) (let b (fwht a)) (let c (fwht b)) (out c))",
        # Duplicate SSA / duplicate input / shadowing input
        "(hlx b22 (in x:F32[4,16] x:F32[4,16]) (out x))",
        "(hlx b23 (in x:F32[4,16]) (let y (fwht x)) (let y (silu x)) (out y))",
        "(hlx b24 (in x:F32[4,16]) (let x (fwht x)) (out x))",
        # Bad type annotation mismatch
        "(hlx b25 (in x:F32[4,16]) (let y:F32[4,32] (fwht x)) (out y))",
    ],
)
def test_static_verifier_rejects_invalid_programs_fail_closed(bad_src: str) -> None:
    """Every type, shape, lattice-geometry, SSA, and cycle violation MUST fail closed with HLXTypeError."""
    prog = parse_hlx(bad_src)
    with pytest.raises(HLXTypeError):
        verify_hlx_program(prog)


def test_parser_rejects_malformed_syntax_fail_closed() -> None:
    """Malformed S-expressions and missing clauses MUST fail closed with HLXSyntaxError."""
    for bad in (
        "",
        "(hlx unclosed (in x:F32[4,16]) (out x)",
        "(not_hlx p (in x:F32[4,16]) (out x))",
        "(hlx p (out x))",
        "(hlx p (in x:F32[4,16]))",
        "(hlx p (in x:F32[4,abc]) (out x))",
        "(hlx p (in x:F32[4,16]) (let a) (out a))",
        "(hlx p (in x:F32[4,16]) (out x)) trailing",
    ):
        with pytest.raises(HLXSyntaxError):
            parse_hlx(bad)


def test_programmatic_cyclic_graph_rejected() -> None:
    """Programmatically built cyclic `HLXProgram` raises `HLXTypeError` cleanly."""
    cyc = HLXProgram(
        name="prog_cycle",
        inputs=(HLXParam("x", HLXType("F32", (4, 16))),),
        nodes=(
            HLXNode(out="a", op="add", args=("x", "b")),
            HLXNode(out="b", op="fwht", args=("a",)),
        ),
        outputs=("b",),
    )
    with pytest.raises(HLXTypeError, match="Cyclic"):
        verify_hlx_program(cyc)


# =============================================================================
# 4. All 6 Provably Exact Algebraic & Hardware Rewrite Passes (Individual + Stacked)
# =============================================================================
def test_pass1_involution_cancellation_fwht_exact() -> None:
    """Pass 1: `fwht(fwht(x)) -> x` (`0` ops, `0 B` HBM, `< 1e-6` exact parity; respects block size)."""
    prog = verify_hlx_program(
        parse_hlx("(hlx p1 (in x:F32[8,64]) (let a (fwht x)) (let b (fwht a)) (out b))")
    )
    opt, rep = optimize_hlx_program(prog)
    assert rep["pass_counts"]["involution_cancel"] == 1
    assert rep["ops_before"] == 2 and rep["ops_after"] == 0
    assert rep["hbm_bytes_after"] == 0

    env = generate_random_hlx_inputs(prog, seed=11)
    cmp_res = compare_hlx_outputs(execute_hlx_torch(prog, env), execute_hlx_torch(opt, env))
    assert cmp_res["ok"] and cmp_res["max_abs_err"] < 1e-5

    # Negative control: mismatched block sizes (16 vs 32) MUST NOT cancel!
    prog_diff = verify_hlx_program(
        parse_hlx("(hlx p1_diff (in x:F32[8,64]) (let a (fwht x block=16)) (let b (fwht a block=32)) (out b))")
    )
    opt_diff, rep_diff = optimize_hlx_program(prog_diff)
    assert rep_diff["pass_counts"]["involution_cancel"] == 0
    assert len(opt_diff.nodes) == 2


def test_pass2_spin8_lie_group_rotor_composition_exact() -> None:
    """Pass 2: `spin8(spin8(x, q1), q2) -> spin8(x, spin8_compose(q2, q1))` (2-rotor, 3-rotor, per-block)."""
    # 2-rotor chain + per-block 3-rotor chain
    src_3 = """(hlx p2_chain
      (in x:F32[8,64] q1:Spin8[8,8] q2:Spin8[8,8] q3:Spin8[8,8,8])
      (let r1 (spin8 x q1))
      (let r2 (spin8 r1 q2))
      (let r3 (spin8 r2 q3))
      (out r3))"""
    prog = verify_hlx_program(parse_hlx(src_3))
    opt, rep = optimize_hlx_program(prog)
    assert rep["pass_counts"]["spin8_compose_fusion"] == 2
    assert sum(1 for nd in opt.nodes if nd.op == "spin8") == 1
    assert sum(1 for nd in opt.nodes if nd.op == "spin8_compose") == 2

    env = generate_random_hlx_inputs(prog, seed=22)
    # Verify orthogonality of composed rotor in SO(8)
    q12 = torch.matmul(env["q2"], env["q1"])
    eye8 = torch.eye(8, dtype=torch.float32)
    assert float(torch.linalg.norm(q12.t() @ q12 - eye8).item()) < 1e-5
    assert abs(float(torch.linalg.det(q12).item()) - 1.0) < 1e-5

    cmp_res = compare_hlx_outputs(execute_hlx_torch(prog, env), execute_hlx_torch(opt, env))
    assert cmp_res["ok"] and cmp_res["max_abs_err"] < 1e-5


def test_pass3_rmsnorm_fwht_nvfp4_epilogue_fusion_exact() -> None:
    """Pass 3: `nvfp4_quant(fwht(rmsnorm(x, w))) -> fused_rmsnorm_fwht_nvfp4(x, w)` (`0 B` intermediate)."""
    src = """(hlx p3
      (in x:F32[8,64] w:F32[64])
      (let n (rmsnorm x w eps=1e-5))
      (let f (fwht n))
      (let q (nvfp4_quant f))
      (out q))"""
    prog = verify_hlx_program(parse_hlx(src))
    opt, rep = optimize_hlx_program(prog)
    assert rep["pass_counts"]["rmsnorm_fwht_nvfp4_fusion"] == 1
    assert rep["ops_before"] == 3 and rep["ops_after"] == 1
    assert opt.nodes[0].op == "fused_rmsnorm_fwht_nvfp4"
    assert rep["cost_after"]["intermediate_write_hbm_bytes"] == 0

    env = generate_random_hlx_inputs(prog, seed=33)
    cmp_res = compare_hlx_outputs(execute_hlx_torch(prog, env), execute_hlx_torch(opt, env))
    assert cmp_res["ok"] and cmp_res["nvfp4_bit_exact"] and cmp_res["max_abs_err"] == 0.0


def test_pass4_shared_fwht_swiglu_fusion_all_forms_exact() -> None:
    """Pass 4: Shared-FWHT SwiGLU fusion fires on duplicated FWHT, shared FWHT, and commuted `mul`."""
    forms = [
        # Duplicated FWHT (50% FWHT cut)
        """(hlx p4_dup
          (in x:F32[8,64] Wg:E8[32,64] Wu:E8[32,64])
          (let h (mul (silu (e8_gemv (fwht x) Wg)) (e8_gemv (fwht x) Wu)))
          (out h))""",
        # Shared FWHT
        """(hlx p4_shared
          (in x:F32[8,64] Wg:E8[32,64] Wu:E8[32,64])
          (let fx (fwht x))
          (let g (silu (e8_gemv fx Wg)))
          (let u (e8_gemv fx Wu))
          (let h (mul g u))
          (out h))""",
        # Commuted mul(up, silu(gate))
        """(hlx p4_comm
          (in x:F32[8,64] Wg:E8[32,64] Wu:E8[32,64])
          (let h (mul (e8_gemv (fwht x) Wu) (silu (e8_gemv (fwht x) Wg))))
          (out h))""",
    ]
    for idx, src in enumerate(forms):
        prog = verify_hlx_program(parse_hlx(src))
        opt, rep = optimize_hlx_program(prog)
        assert rep["pass_counts"]["shared_fwht_swiglu_fusion"] == 1
        assert rep["ops_after"] == 1
        assert opt.nodes[0].op == "fused_e8_gate_up_silu"
        assert rep["cost_after"]["intermediate_write_hbm_bytes"] == 0

        env = generate_random_hlx_inputs(prog, seed=44 + idx)
        cmp_res = compare_hlx_outputs(execute_hlx_torch(prog, env), execute_hlx_torch(opt, env))
        assert cmp_res["ok"] and cmp_res["max_abs_err"] < 1e-5


def test_pass5_zero_hbm_tans_e8_register_fusion_exact() -> None:
    """Pass 5: `e8_gemv(x, tans_decode(stream)) -> fused_reg_shfl_tans_e8_gemv(x, stream)` (`0 B` SMEM)."""
    src = """(hlx p5
      (in x:F32[8,64] Ts:TANS[64,64])
      (let w (tans_decode Ts))
      (let y (e8_gemv x w))
      (out y))"""
    prog = verify_hlx_program(parse_hlx(src))
    opt, rep = optimize_hlx_program(prog)
    assert rep["pass_counts"]["tans_e8_reg_shfl_fusion"] == 1
    assert rep["ops_before"] == 2 and rep["ops_after"] == 1
    assert opt.nodes[0].op == "fused_reg_shfl_tans_e8_gemv"
    assert rep["smem_tans_table_bytes_before"] == 4096
    assert rep["smem_tans_table_bytes_after"] == 0

    env = generate_random_hlx_inputs(prog, seed=55)
    out_unopt = execute_hlx_torch(prog, env)
    out_opt, tel_opt = execute_hlx_torch(opt, env, return_telemetry=True)
    assert tel_opt["reg_shfl_tans_calls"] == 1
    assert tel_opt["reg_shfl_smem_bytes_read"] == 0
    cmp_res = compare_hlx_outputs(out_unopt, out_opt)
    assert cmp_res["ok"] and cmp_res["max_abs_err"] < 1e-5


def test_pass6_zero_logit_hbm_sampling_fusion_argmax_and_topk_exact() -> None:
    """Pass 6: `argmax/topk(e8_gemv(x, W_lm)) -> fused_e8_lmhead_sample` (`100%` logit HBM eliminated)."""
    for mode, src in (
        ("argmax", "(hlx p6_arg (in x:F32[8,64] Wlm:E8[512,64]) (let lg (e8_gemv x Wlm)) (let tk (argmax lg)) (out tk))"),
        ("topk", "(hlx p6_top (in x:F32[8,64] Wlm:E8[512,64]) (let lg (e8_gemv x Wlm)) (let tk (topk lg k=5)) (out tk))"),
    ):
        prog = verify_hlx_program(parse_hlx(src))
        opt, rep = optimize_hlx_program(prog)
        assert rep["pass_counts"]["zero_logit_hbm_lmhead_fusion"] == 1
        assert rep["ops_before"] == 2 and rep["ops_after"] == 1
        assert opt.nodes[0].op == "fused_e8_lmhead_sample"
        assert opt.nodes[0].attr_dict()["mode"] == mode
        assert rep["logit_hbm_bytes_before"] > 0
        assert rep["logit_hbm_bytes_after"] == 0

        env = generate_random_hlx_inputs(prog, seed=66)
        cmp_res = compare_hlx_outputs(execute_hlx_torch(prog, env), execute_hlx_torch(opt, env))
        assert cmp_res["ok"] and cmp_res["exact_int_matches"] and cmp_res["max_abs_err"] == 0.0


def test_full_decode_block_all_6_passes_stacked_parity_and_hbm_ge_4x() -> None:
    """Full decode block fires all 6 passes, cuts HBM >= 4x, and proves `< 1e-4` exact numerical parity."""
    prog = verify_hlx_program(parse_hlx(CANONICAL_DECODE_BLOCK_HLX))
    opt, rep = optimize_hlx_program(prog)

    for pname in BUILTIN_PASS_NAMES:
        assert rep["pass_counts"][pname] >= 1, f"Pass {pname} did not fire"
    assert rep["ops_before"] == 17 and rep["ops_after"] == 6
    assert rep["launches_eliminated"] == 11
    assert rep["hbm_reduction_ratio"] >= 4.0
    assert rep["logit_hbm_bytes_after"] == 0
    assert rep["smem_tans_table_bytes_after"] == 0

    env = generate_random_hlx_inputs(prog, seed=2026)
    cmp_res = compare_hlx_outputs(execute_hlx_torch(prog, env), execute_hlx_torch(opt, env))
    assert cmp_res["ok"]
    assert cmp_res["max_abs_err"] < DEFAULT_MAX_ABS_ERR_TOL
    assert cmp_res["nvfp4_bit_exact"]
    assert cmp_res["exact_int_matches"]


# =============================================================================
# 5. Blackwell PTX 8.7 (`sm_120a` & `sm_121a`) Codegen & Wave 19B Validation
# =============================================================================
def test_blackwell_ptx_87_codegen_sm120a_and_sm121a() -> None:
    """Emitted Blackwell PTX 8.7 passes Wave 19B `validate_ptx_snippet` with lop3/prmt/shfl and 0 SMEM."""
    prog = verify_hlx_program(parse_hlx(CANONICAL_DECODE_BLOCK_HLX))
    opt, _ = optimize_hlx_program(prog)

    for tgt in BLACKWELL_PTX_TARGETS:
        ptx_src, val = emit_hlx_blackwell_ptx(opt, target=tgt, validate=True)
        # Re-verify independently with Wave 19B validator
        recheck = validate_ptx_snippet(ptx_src, require_zero_smem=True, strict=True)
        assert val == recheck
        assert val["valid"] is True
        assert val["ptx_version"] == "8.7"
        assert val["target"] == tgt
        assert val["lop3_instructions"] > 0
        assert val["prmt_instructions"] > 0
        assert val["mul_f16x2_instructions"] > 0
        assert val["shfl_sync_instructions"] > 0
        assert val["smem_load_instructions"] == 0
        assert val["smem_store_instructions"] == 0

    with pytest.raises(ValueError, match="Unsupported Blackwell PTX target"):
        emit_hlx_blackwell_ptx(opt, target="sm_80")


# =============================================================================
# 6. User Refinement #1: Python-AST -> `.hlx` Auto-Lifter (`lift_python_to_hlx`)
# =============================================================================
def test_lift_python_to_hlx_epilogue_and_swiglu_and_full_decode_block() -> None:
    """Python-AST auto-lifter turns readable PyTorch code into verified `.hlx` with 100% pass fusion."""
    # Snippet A: variable reassignment epilogue `y = rmsnorm(x, w); y = fwht(y); q = nvfp4_quant(y)`
    py_epilogue = """
y = rmsnorm(x, w)
y = fwht(y)
q = nvfp4_quant(y)
"""
    p_epi = lift_python_to_hlx(py_epilogue, input_specs={"x": "F32[4,64]", "w": "F32[64]"})
    opt_epi, rep_epi = optimize_hlx_program(p_epi)
    assert rep_epi["pass_counts"]["rmsnorm_fwht_nvfp4_fusion"] == 1
    assert len(opt_epi.nodes) == 1 and opt_epi.nodes[0].op == "fused_rmsnorm_fwht_nvfp4"
    env_epi = generate_random_hlx_inputs(p_epi, seed=71)
    cmp_epi = compare_hlx_outputs(execute_hlx_torch(p_epi, env_epi), execute_hlx_torch(opt_epi, env_epi))
    assert cmp_epi["ok"] and cmp_epi["nvfp4_bit_exact"] and cmp_epi["max_abs_err"] == 0.0

    # Snippet B: inline SwiGLU expression with `*` operator & auto-inferred shapes (no input_specs!)
    py_swiglu = "h = silu(e8_gemv(fwht(x), Wg)) * e8_gemv(fwht(x), Wu)"
    p_sw = lift_python_to_hlx(py_swiglu)
    opt_sw, rep_sw = optimize_hlx_program(p_sw)
    assert rep_sw["pass_counts"]["shared_fwht_swiglu_fusion"] == 1
    assert len(opt_sw.nodes) == 1 and opt_sw.nodes[0].op == "fused_e8_gate_up_silu"
    env_sw = generate_random_hlx_inputs(p_sw, seed=72)
    cmp_sw = compare_hlx_outputs(execute_hlx_torch(p_sw, env_sw), execute_hlx_torch(opt_sw, env_sw))
    assert cmp_sw["ok"] and cmp_sw["max_abs_err"] < 1e-5

    # Snippet C: full idiomatic `REFERENCE_PYTHON_DECODE_BLOCK` function definition
    p_full = lift_python_to_hlx(REFERENCE_PYTHON_DECODE_BLOCK)
    opt_full, rep_full = optimize_hlx_program(p_full)
    assert all(rep_full["pass_counts"][k] >= 1 for k in BUILTIN_PASS_NAMES)
    assert rep_full["ops_before"] == 17 and rep_full["ops_after"] == 6
    assert rep_full["hbm_reduction_ratio"] >= 4.0

    # Snippet D: return_source=True returns parseable canonical `.hlx`
    hlx_str = lift_python_to_hlx(py_epilogue, return_source=True)
    assert isinstance(hlx_str, str)
    assert format_hlx(verify_hlx_program(parse_hlx(hlx_str))) == hlx_str


def test_lift_python_to_hlx_rejects_unsafe_or_invalid_python() -> None:
    """AST lifter fails closed on imports, exec/eval, loops, unknown calls, and syntax errors."""
    for bad_py in (
        "import os\ny = fwht(x)",
        "y = eval('fwht(x)')",
        "while True:\n    y = fwht(x)",
        "y = unknown_evil_fn(x)",
        "def broken(:",
        "",
    ):
        with pytest.raises(HLXSyntaxError):
            lift_python_to_hlx(bad_py)


# =============================================================================
# 7. User Refinement #2: Verified Self-Evolving Rewrite Rule Registry
# =============================================================================
def test_rule_evolution_engine_promotes_valid_rules_and_applies_them() -> None:
    """Valid exact cost-reducing rules (`neg(neg(x))->x` and `scale(scale(x,a),b)->scale(x,a*b)`) promote."""
    engine = HLXRuleEvolutionEngine(seed=909, num_stress_trials=5)

    # Rule 1 (1-arg program-level): double negation involution `neg(neg(x)) -> x`
    def match_dneg(prog: HLXProgram) -> bool:
        prod = {nd.out: nd for nd in prog.nodes}
        return any(
            nd.op == "neg" and prod.get(nd.args[0]) is not None and prod[nd.args[0]].op == "neg"
            for nd in prog.nodes
        )

    def rewrite_dneg(prog: HLXProgram) -> HLXProgram:
        prod = {nd.out: nd for nd in prog.nodes}
        for nd in prog.nodes:
            if nd.op == "neg":
                inner = prod.get(nd.args[0])
                if inner is not None and inner.op == "neg":
                    return _replace_uses_helper(prog, nd.out, inner.args[0])
        return prog

    r1 = engine.propose_and_verify_rule(
        "double_neg_cancel",
        match_dneg,
        rewrite_dneg,
        ["(hlx c1 (in x:F32[4,16]) (let a (neg x)) (let b (neg a)) (out b))"],
        description="Cancel double negation involution",
    )
    assert r1.accepted and r1.promoted
    assert r1.max_abs_err == 0.0
    assert r1.ops_reduced == 2 and r1.hbm_bytes_saved > 0
    assert r1.stress_trials_run == 5

    # Rule 2 (2-arg node-level): fuse nested scalar scaling `scale(scale(x, a), b) -> scale(x, a*b)`
    def match_scale2(prog: HLXProgram, idx: int) -> bool:
        nd = prog.nodes[idx]
        if nd.op != "scale":
            return False
        prod = {n.out: n for n in prog.nodes}
        inner = prod.get(nd.args[0])
        return inner is not None and inner.op == "scale"

    def rewrite_scale2(prog: HLXProgram, idx: int) -> HLXProgram:
        nd = prog.nodes[idx]
        prod = {n.out: n for n in prog.nodes}
        inner = prod[nd.args[0]]
        a_val = float(inner.attr_dict().get("alpha", 1.0))
        b_val = float(nd.attr_dict().get("alpha", 1.0))
        fused = HLXNode(
            out=nd.out,
            op="scale",
            args=(inner.args[0],),
            attrs=(("alpha", a_val * b_val),),
        )
        new_nodes = prog.nodes[:idx] + (fused,) + prog.nodes[idx + 1 :]
        return HLXProgram(name=prog.name, inputs=prog.inputs, nodes=new_nodes, outputs=prog.outputs)

    r2 = engine.propose_and_verify_rule(
        "scale_compose",
        match_scale2,
        rewrite_scale2,
        ["(hlx c2 (in x:F32[4,16]) (let a (scale x alpha=1.5)) (let b (scale a alpha=2.0)) (out b))"],
        description="Compose consecutive scalar multiplications",
    )
    assert r2.accepted and r2.promoted
    assert r2.max_abs_err < DEFAULT_MAX_ABS_ERR_TOL
    assert r2.ops_reduced == 1 and r2.hbm_bytes_saved > 0
    assert [r.name for r in engine.active_rules] == ["double_neg_cancel", "scale_compose"]

    # Verify engine.optimize applies BOTH built-in passes AND newly promoted rules together!
    combo = verify_hlx_program(
        parse_hlx(
            "(hlx combo (in x:F32[4,16]) "
            "(let a (fwht x)) (let b (fwht a)) "
            "(let c (neg b)) (let d (neg c)) "
            "(let e (scale d alpha=0.5)) (let f (scale e alpha=4.0)) "
            "(out f))"
        )
    )
    opt_combo, rep_combo = engine.optimize(combo)
    assert rep_combo["ops_before"] == 6 and rep_combo["ops_after"] == 1
    assert opt_combo.nodes[0].op == "scale" and opt_combo.nodes[0].attr_dict()["alpha"] == pytest.approx(2.0)

    env = generate_random_hlx_inputs(combo, seed=910)
    cmp_res = compare_hlx_outputs(execute_hlx_torch(combo, env), execute_hlx_torch(opt_combo, env))
    assert cmp_res["ok"] and cmp_res["max_abs_err"] < 1e-5


def test_rule_evolution_engine_rejects_wrong_nonterminating_costly_unsafe_and_noncode_rules() -> None:
    """Sandbox MUST reject mathematically wrong, oscillating, expanding, unsafe, and non-code rules."""
    engine = HLXRuleEvolutionEngine(seed=404, num_stress_trials=4)
    tc_silu = "(hlx t_silu (in x:F32[4,16]) (let y (silu x)) (out y))"
    tc_add = "(hlx t_add (in a:F32[4,16] b:F32[4,16]) (let y (add a b)) (out y))"

    # 1. Mathematically WRONG candidate rule (`silu(x) -> x`) -> rejected on numerical equivalence!
    res_wrong = engine.propose_and_verify_rule(
        "wrong_drop_silu",
        lambda p: any(nd.op == "silu" for nd in p.nodes),
        lambda p: _replace_uses_helper(p, p.nodes[0].out, p.nodes[0].args[0]),
        [tc_silu],
    )
    assert not res_wrong.accepted and not res_wrong.promoted
    assert any("numerical_equivalence_failed" in r for r in res_wrong.rejection_reasons)

    # 2. Oscillating non-terminating rule (`add(a, b) -> add(b, a)`) -> rejected on cycle guard!
    def rewrite_swap_add(p: HLXProgram) -> HLXProgram:
        nd = p.nodes[0]
        swapped = HLXNode(out=nd.out, op="add", args=(nd.args[1], nd.args[0]))
        return HLXProgram(name=p.name, inputs=p.inputs, nodes=(swapped,), outputs=p.outputs)

    res_osc = engine.propose_and_verify_rule(
        "oscillating_add_comm",
        lambda p: any(nd.op == "add" for nd in p.nodes),
        rewrite_swap_add,
        [tc_add],
    )
    assert not res_osc.accepted and not res_osc.promoted
    assert any("non_terminating" in r for r in res_osc.rejection_reasons)

    # 3. Cost-increasing rule (`silu(x) -> neg(neg(silu(x)))`) -> rejected on cost/termination!
    def rewrite_expand(p: HLXProgram) -> HLXProgram:
        nd = p.nodes[0]
        n1 = HLXNode(out="ex1", op="neg", args=(nd.out,))
        n2 = HLXNode(out="ex2", op="neg", args=("ex1",))
        return HLXProgram(name=p.name, inputs=p.inputs, nodes=(nd, n1, n2), outputs=("ex2",))

    res_expand = engine.propose_and_verify_rule(
        "expanding_noop",
        lambda p: len(p.nodes) == 1 and p.nodes[0].op == "silu",
        rewrite_expand,
        [tc_silu],
    )
    assert not res_expand.accepted and not res_expand.promoted
    assert any("no_strict_cost_reduction" in r for r in res_expand.rejection_reasons)

    # 4. Unsafe rule referencing `os` / `eval` -> rejected by domain/sandbox guard BEFORE running!
    def unsafe_rewriter(p: HLXProgram) -> HLXProgram:
        _ = os.getcwd()
        return p

    res_unsafe = engine.propose_and_verify_rule(
        "unsafe_os_rule",
        lambda p: True,
        unsafe_rewriter,
        [tc_silu],
    )
    assert not res_unsafe.accepted and not res_unsafe.promoted
    assert any("forbidden" in r for r in res_unsafe.rejection_reasons)

    # 5. Non-code prose test case -> rejected by domain guard!
    res_noncode = engine.propose_and_verify_rule(
        "noncode_rule",
        lambda p: True,
        lambda p: p,
        ["optimize my marketing email please"],
    )
    assert not res_noncode.accepted and not res_noncode.promoted
    assert any("invalid_test_case" in r for r in res_noncode.rejection_reasons)

    # 6. Invalid / reserved rule name -> rejected!
    res_badname = engine.propose_and_verify_rule(
        "../Evil Rule!",
        lambda p: True,
        lambda p: p,
        [tc_silu],
    )
    assert not res_badname.accepted and not res_badname.promoted
    assert any("invalid_rule_name" in r for r in res_badname.rejection_reasons)

    # Nothing unsafe or wrong was ever promoted!
    assert engine.active_rules == ()


# =============================================================================
# 8. End-to-End Compiler Benchmark & Repository Hygiene (Strict LF + No HELIX_*)
# =============================================================================
def test_benchmark_helix_lang_compiler_end_to_end() -> None:
    """Full end-to-end Wave 25B compiler benchmark passes all gates cleanly on CPU."""
    rep = benchmark_helix_lang_compiler(seed=2026)
    assert rep["ok"] is True
    assert rep["roundtrip"]["text_roundtrip_exact"] is True
    assert rep["roundtrip"]["bytecode_unopt_roundtrip_exact"] is True
    assert rep["roundtrip"]["bytecode_opt_roundtrip_exact"] is True
    assert rep["density"]["unoptimized"]["hlxb_byte_density_vs_python"] >= 4.0
    assert rep["density"]["optimized"]["hlxb_byte_density_vs_python"] >= 4.0
    assert rep["optimization"]["all_6_passes_fired"] is True
    assert rep["optimization"]["hbm_reduction_ratio"] >= 4.0
    assert rep["optimization"]["logit_hbm_bytes_after"] == 0
    assert rep["optimization"]["smem_tans_table_bytes_after"] == 0
    assert rep["execution_parity"]["max_abs_err"] < DEFAULT_MAX_ABS_ERR_TOL
    assert rep["execution_parity"]["exact_int_matches"] is True
    assert rep["execution_parity"]["nvfp4_bit_exact"] is True
    assert rep["python_auto_lifter"]["all_6_passes_fired"] is True
    assert rep["python_auto_lifter"]["parity_vs_canonical_max_abs_err"] < DEFAULT_MAX_ABS_ERR_TOL
    assert rep["ptx_validation"]["all_targets_valid"] is True
    assert rep["rule_evolution"]["valid_rule_promoted"] is True
    assert rep["rule_evolution"]["invalid_rule_rejected"] is True
    assert all(rep["negative_controls"].values())


def test_strict_lf_and_zero_unregistered_settings_tokens() -> None:
    """New Wave 25B files MUST use strict LF (`\\n`, zero `\\r`) and zero unregistered settings tokens."""
    repo_root = Path(__file__).resolve().parents[1]
    token_re = re.compile(r"HEL" + r"IX_[A-Z0-9_]+")
    for rel in ("qwen_learning/helix_lang_ir.py", "tests/test_helix_lang_ir.py"):
        fpath = repo_root / rel
        raw = fpath.read_bytes()
        assert b"\r" not in raw, f"CR (\\r) found in {rel}"
        text = raw.decode("utf-8")
        found = token_re.findall(text)
        assert found == [], f"Unexpected settings-pattern tokens in {rel}: {found}"
