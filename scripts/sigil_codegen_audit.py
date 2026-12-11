#!/usr/bin/env python
"""Regenerable compile-only audit of the HELIX/SIGIL/HLX/TAURUS code generators.

Companion to ``docs/LANGUAGE_AND_LEARNERS_AUDIT.md``.  NO GPU is ever touched: the script forces
``CUDA_VISIBLE_DEVICES=-1`` and only runs emitters (pure string generation), ``ptxas`` (offline
assembler) and, optionally, Triton in compile-only mode.  Stdlib + existing repo modules only
(Triton/tokenizers are optional and detected at run time).

Sections (``--section``):
  sigil     - does a SIGIL chain really fuse?  distinct chains vs distinct PTX; opcode coverage;
              `.sgb` size vs source; encoding density vs JSON/plain-text baselines (token counts
              use the Qwen tokenizer.json when the ``tokenizers`` package is importable).
  emitters  - call every zero-argument ``emit_*ptx*`` function in the PTX emitter modules for
              sm_120a and sm_121a, run ``ptxas -v``, and report registers / spills / smem /
              static PTX instruction mix (vector width of loads, packed-vs-scalar math ...).
  triton    - (needs a Python with ``triton``; auto-respawned in the helix-blackwell venv) compile
              the *live* Triton E8 GEMV kernels offline for sm_120 / sm_121 and report the static
              per-weight instruction cost of the main loop vs the memory roofline.
  all       - everything above.

Usage (from repo root, PowerShell):
  $env:CUDA_VISIBLE_DEVICES='-1'
  python -B scripts/sigil_codegen_audit.py --section all --out <dir>

Outputs ``<out>/sigil_codegen_audit.json`` (+ ``.md`` summary).  Default <out> is the opencode temp dir
on Windows or the system temp dir elsewhere.  Nothing is written inside the repo.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # compile-only audit: never touch the GPU
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_OUT = Path(r"C:\Users\natha\AppData\Local\Temp\opencode") if os.name == "nt" else Path(tempfile.gettempdir())
VENV_PY = Path(r"C:\Users\natha\.venvs\helix-blackwell\Scripts\python.exe")
ARCHS = ("sm_120a", "sm_121a")

# Hardware constants used by the roofline notes (RTX 5090; public spec numbers)
HBM_GBPS = 1790.0          # GDDR7
SMS = 170
CLOCK_GHZ = 2.4
LANES_PER_SM = 128         # FP32 lanes / SM


# ----------------------------------------------------------------------------- ptxas helpers
_RE = {
    "regs": re.compile(r"Used\s+(\d+)\s+registers"),
    "stack": re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"),
    "smem": re.compile(r"(\d+)\s+bytes\s+smem"),
    "cmem": re.compile(r"(\d+)\s+bytes\s+cmem\[0\]"),
    "bar": re.compile(r"used\s+(\d+)\s+barriers"),
    "entry": re.compile(r"Compiling entry function '([^']+)'"),
}


def find_ptxas() -> str | None:
    try:
        from qwen_learning.hlx_blackwell_cubin_engine import discover_ptxas
        p = discover_ptxas(arch="sm_120a")
        if p:
            return str(p)
    except Exception:
        pass
    import shutil
    return shutil.which("ptxas")


def run_ptxas(ptxas: str, ptx: str, arch: str, tmp: Path, tag: str) -> dict:
    f = tmp / f"{tag}.{arch}.ptx"
    f.write_text(ptx, encoding="utf-8", newline="\n")
    out = tmp / f"{tag}.{arch}.cubin"
    t = time.perf_counter()
    p = subprocess.run([ptxas, "-v", f"--gpu-name={arch}", str(f), "-o", str(out)], capture_output=True, text=True)
    ms = (time.perf_counter() - t) * 1000.0
    txt = p.stdout + "\n" + p.stderr
    r: dict = {"rc": p.returncode, "ptxas_ms": round(ms, 1)}
    if p.returncode != 0:
        r["error"] = txt.strip()[-300:]
        return r
    for key in ("regs", "smem", "cmem", "bar"):
        m = _RE[key].search(txt)
        r[key] = int(m.group(1)) if m else 0
    m = _RE["stack"].search(txt)
    r["stack"], r["spill_st"], r["spill_ld"] = (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0)
    r["cubin_bytes"] = out.stat().st_size if out.exists() else 0
    return r


# ----------------------------------------------------------------------------- static PTX mix
_INSTR = re.compile(r"^\s*(@!?%\w+\s+)?([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*)\b")
_LD = re.compile(r"\bld\.(?:global|const)(?:\.[a-z]+)*?(?:\.(v[24]))?\.([busf]\d+|b\d+)\b")


def ptx_mix(ptx: str) -> dict:
    ops = collections.Counter()
    pred = 0
    n = 0
    ld_bytes = collections.Counter()   # bytes-per-load histogram (global)
    st_bytes = collections.Counter()
    back_bra = 0
    labels: dict[str, int] = {}
    lines = [ln.split("//", 1)[0].rstrip() for ln in ptx.splitlines()]
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*([A-Za-z_$][\w$]*):", ln)
        if m:
            labels[m.group(1)] = i
    for i, ln in enumerate(lines):
        s = ln.strip()
        while s.startswith(("{", "}")):
            s = s[1:].strip()
        if not s or s.startswith((".", "//")) or s.endswith(":") or ":" in s.split()[0]:
            continue
        m = _INSTR.match(s)
        if not m:
            continue
        n += 1
        if m.group(1):
            pred += 1
        op = m.group(2)
        ops[op] += 1
        mb = re.match(r"bra(?:\.uni)?\s+([A-Za-z_$][\w$]*)", s[len(m.group(1) or ""):].strip()) if op.startswith("bra") else None
        if mb and labels.get(mb.group(1), 10**9) < i:
            back_bra += 1
        if op.startswith(("ld.global", "ld.const")):
            vec = 4 if ".v4" in op else 2 if ".v2" in op else 1
            tm = re.search(r"\.[busf](\d+)$", op)
            sz = (int(tm.group(1)) // 8 if tm else 4) * vec
            ld_bytes[sz] += 1
        if op.startswith("st.global"):
            vec = 4 if ".v4" in op else 2 if ".v2" in op else 1
            tm = re.search(r"\.[busf](\d+)$", op)
            sz = (int(tm.group(1)) // 8 if tm else 4) * vec
            st_bytes[sz] += 1
    def c(prefixes):
        return sum(v for k, v in ops.items() if k.startswith(prefixes))
    f32_math = c(("add.f32", "sub.f32", "mul.f32", "fma.rn.f32", "mad.f32", "max.f32", "min.f32", "neg.f32", "abs.f32",
                  "add.rn.f32", "mul.rn.f32", "ex2", "rsqrt", "rcp", "div"))
    packed = c(("add.f16x2", "mul.f16x2", "fma.rn.f16x2", "add.bf16x2", "mul.bf16x2", "fma.rn.bf16x2",
                "add.rn.f16x2", "mul.rn.f16x2", "add.rn.bf16x2", "mul.rn.bf16x2"))
    return {
        "instr": n,
        "predicated": pred,
        "ld_global_hist_bytes": dict(sorted(ld_bytes.items())),
        "st_global_hist_bytes": dict(sorted(st_bytes.items())),
        "ld_global_total": sum(ld_bytes.values()),
        "ld_global_ge16B": sum(v for k, v in ld_bytes.items() if k >= 16),
        "ld_global_le2B": sum(v for k, v in ld_bytes.items() if k <= 2),
        "ld_nc": c(("ld.global.nc",)),
        "f32_math": f32_math,
        "packed_f16x2": packed,
        "cvt": c(("cvt",)),
        "int_addr_math": c(("mul.wide", "mad.wide", "add.s64", "add.u64", "shl.b64", "cvt.u64", "cvt.s64")),
        "shfl": c(("shfl",)),
        "bar_sync": c(("bar.", "barrier")),
        "cp_async": c(("cp.async",)),
        "mma": c(("mma.", "wgmma", "tcgen05")),
        "prefetch": c(("prefetch",)),
        "pdl": c(("griddepcontrol",)),
        "atom_red": c(("atom.", "red.")),
        "back_edges": back_bra,
    }


# ----------------------------------------------------------------------------- SIGIL section
def section_sigil(ptxas: str | None, tmp: Path) -> dict:
    from qwen_learning import sigil_lang_runtime as S
    from qwen_learning import sigil_workflow_ir as W
    res: dict = {}

    # (1) Does an arbitrary chain fuse / compile to something op-specific?
    chains = ["@c>~8>*>+>%z>!", "~8>*>%z", "*>*>*", "@>@>@", "$>$>$", "?k>s*>*>+", "#p>@>~4>*", "^>^>^",
              "%z>+>%r", "*>%z", "+>*>~8", "~4>*", "@>*", "?8>*>s*>*>+4>%z>!"]
    seen: dict[str, list[str]] = collections.defaultdict(list)
    rows = []
    for ch in chains:
        src = f"kX: {ch}"
        try:
            ptx = S.compile_sigil_to_ptx(src, arch="sm_120a")["kX"]
        except Exception as e:  # noqa: BLE001
            rows.append({"chain": ch, "error": repr(e)[:120]})
            continue
        key = hashlib.sha1(ptx.encode()).hexdigest()[:10]
        seen[key].append(ch)
        row = {"chain": ch, "ptx_sha": key, "ptx_lines": len(ptx.splitlines())}
        if ptxas:
            row.update(run_ptxas(ptxas, ptx, "sm_120a", tmp, f"sgl_{key}"))
        rows.append(row)
    res["fusion_probe"] = {
        "n_chains": len(chains),
        "n_distinct_ptx": len(seen),
        "groups": [v for v in seen.values()],
        "rows": rows,
        "interpretation": "N distinct chains collapsing into few PTX bodies => the compiler selects a template; it does not "
                          "generate a kernel from the op sequence.",
    }
    # (2) Does optimize_sigil_with_egraph feed compile? (static check)
    src = inspect.getsource(S.compile_sigil_to_cubin) + inspect.getsource(S.compile_sigil_to_ptx)
    res["optimizer_wired_into_compile"] = "optimize_sigil_with_egraph" in src
    # (3) fallback template ignores operands/semantics
    ptx_k0 = S.compile_sigil_to_ptx("k0: @c>~8>*>+>%z>!")["k0"]
    res["generic_fallback_params"] = re.findall(r"\.param\s+\.(\w+)\s+(\w+)", ptx_k0)
    res["generic_fallback_has_row_reduction"] = bool(re.search(r"shfl|red\.|bar\.sync", ptx_k0))
    # (4) sizes: source vs bytecode vs sgb vs ptx
    try:
        sgb = S.seal_sigil_bytecode("sgl_uva_fp8_gemv: w,s,x -> @>~8>*", include_cubins=bool(ptxas))
        src_b = len(b"sgl_uva_fp8_gemv: w,s,x -> @>~8>*")
        prog = S.parse_sigil("sgl_uva_fp8_gemv: w,s,x -> @>~8>*")
        res["sgb_probe"] = {"source_bytes": src_b, "bytecode_bytes": len(prog.kernels[0].encode_bytecode()),
                            "sgb_bytes_with_cubins": len(sgb), "ptx_bytes": len(S.compile_sigil_to_ptx(prog)["sgl_uva_fp8_gemv"])}
    except Exception as e:  # noqa: BLE001
        res["sgb_probe"] = {"error": repr(e)[:200]}
    # (5) opcode table
    res["opcodes"] = {"n_primary": len(S.SIGIL_OPCODES), "chars": "".join(S.SIGIL_OPCODES),
                      "n_with_modifiers": sum(len(m) for _, m in S.SIGIL_OPCODES.values())}
    # (6) syntax collision between the two SIGIL dialects
    res["dialects"] = {
        "runtime_dialect_example": S.SIGIL_SRC_UVA_FP8_GEMV_AUTO,
        "workflow_ir_dialect_example": W.SIGIL_KERNEL_PROGRAMS["bnb_lmhead_sampler"]["source"].replace("\n", " ; "),
        "workflow_ir_kernels": list(W.SIGIL_KERNEL_PROGRAMS),
        "parse_workflow_kernels_with_runtime_parser": {},
    }
    for k, v in W.SIGIL_KERNEL_PROGRAMS.items():
        try:
            S.parse_sigil(v["source"])
            res["dialects"]["parse_workflow_kernels_with_runtime_parser"][k] = "parses"
        except Exception as e:  # noqa: BLE001
            res["dialects"]["parse_workflow_kernels_with_runtime_parser"][k] = "FAILS: " + repr(e)[:90]

    # (7) encoding density: ComfyUI 1-char workflow vs JSON vs plain text vs compact JSON params
    expr = "C0>L->D768x768>K28:7.5:dpmpp_2m:karras>U1.5>K14:0.45>V>R0>S"
    wf = W.compile_sigil_comfy(expr, prompt="a lighthouse at dusk", seed=1)
    wf_json = json.dumps(wf, indent=None, separators=(",", ":"))
    wf_json_pretty = json.dumps(wf, indent=2)
    plain = "txt2img ckpt=default size=768x768 steps=28 cfg=7.5 sampler=dpmpp_2m sched=karras hires=1.5 hires_steps=14 hires_denoise=0.45 upscale=esrgan save"
    compact = json.dumps({"size": [768, 768], "steps": 28, "cfg": 7.5, "sampler": "dpmpp_2m", "scheduler": "karras",
                          "hires": {"scale": 1.5, "steps": 14, "denoise": 0.45}, "upscale": "esrgan"}, separators=(",", ":"))
    texts = {"sigil_1char": expr, "plain_kv_text": plain, "compact_json_params": compact,
             "comfy_api_json_minified": wf_json, "comfy_api_json_pretty": wf_json_pretty}
    dens = {k: {"bytes": len(v.encode()), "chars": len(v)} for k, v in texts.items()}
    tok = _load_tokenizer()
    if tok is not None:
        for k, v in texts.items():
            dens[k]["qwen_tokens"] = len(tok.encode(v).ids)
        # kernel-program dialect: SIGIL expression form vs Python/Torch equivalent
        torch_equiv = ("def bnb_lmhead_sample(x, w0, w1, s0):\n    h = rms_norm(x, w0)\n    c = bnb_prune(h, w1, s0)\n"
                       "    return top_p_sample(c)\n")
        sg = W.SIGIL_KERNEL_PROGRAMS["bnb_lmhead_sampler"]["source"]
        dens["kernel_sigil_bnb_lmhead"] = {"bytes": len(sg), "qwen_tokens": len(tok.encode(sg).ids)}
        dens["kernel_python_equiv"] = {"bytes": len(torch_equiv), "qwen_tokens": len(tok.encode(torch_equiv).ids)}
        # worst case: tokens-per-char of 1-char opcodes (rare symbols are multi-token)
        dens["sigil_chain_probe"] = {c: len(tok.encode(c).ids) for c in ("@c>~8>*>+>%z>!", "rmsnorm>dequant_fp8>gemv>add>rmsnorm>pdl")}
    res["encoding_density"] = dens
    return res


def _load_tokenizer():
    try:
        from tokenizers import Tokenizer
    except Exception:
        return None
    # NOTE: state/compressed/*/tokenizer.json are 15-byte "Entry not found" placeholders on this PC,
    # so fall back to any real (>1 kB) tokenizer.json (the omni release ships a Qwen-family one).
    cands = [p for p in list((REPO / "state").glob("*/tokenizer.json")) + list((REPO / "state").glob("*/*/tokenizer.json"))
             if p.stat().st_size > 1000]
    for cand in sorted(cands):
        try:
            return Tokenizer.from_file(str(cand))
        except Exception:
            continue
    return None


# ----------------------------------------------------------------------------- emitter sweep
EMITTER_MODULES = [
    "hlx_blackwell_cubin_engine", "hlx_blackwell_fused_transformer_cubins", "hlx_deltanet_conv1d_kernels",
    "blackwell_fused_deltanet_decode_mega_cubin", "blackwell_batched_moe_expert_coalescer_cubin",
    "blackwell_preconditioned_lmhead_bnb_cubin", "blackwell_hierarchical_lmhead_cubin", "blackwell_gpu_sampler_cubin",
    "blackwell_fp8_tensorcore_mma_gemm_cubin", "blackwell_fused_fp8_qkvz_inproj_cubin",
    "blackwell_fused_fullattn_gqa_mega_cubin", "blackwell_fp8_nvfp4_kv_attention_cubin", "blackwell_persistent_layer_cubin",
    "blackwell_unified_moe_tier_dispatcher_cubin", "blackwell_parallel_tree_verify_accept_cubin",
    "blackwell_parallel_tree_verify_cubin", "blackwell_fused_hc_residual_norm_cubin", "blackwell_pdl_layer_pipeline_cubin",
    "blackwell_async_tma_layer_overlap_cubin", "blackwell_compressed_wire_vvram_cubin", "blackwell_deltanet_chunk_wy_cubin",
    "blackwell_flash_prefill_gqa_fp8_cubin", "blackwell_burst8_spec_controller_cubin", "blackwell_fused_ple_embed_cubin",
    "blackwell_gpu_ple_gather_cubin", "blackwell_ple_e8_uva_direct_cubin", "blackwell_profile_guided_cubin_autotuner",
    "hlx_evolutionary_ptx_superopt", "sigil_12plus1_shortcut", "taurus_cuda_kernels", "blackwell_ptx_microkernels",
]
EMIT_NAME = re.compile(r"^(emit_.*ptx.*|emit_ptx_.*)$")


def callable_zero_arg(fn) -> dict | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    kw: dict = {}
    for name, p in sig.parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is inspect._empty:
            return None  # needs a required arg (e.g. kernel_name) -> skipped
    if "arch" in sig.parameters:
        kw["arch"] = None  # filled per arch
    return kw


def section_emitters(ptxas: str | None, tmp: Path, only: str | None = None) -> dict:
    out: list[dict] = []
    skipped: list[str] = []
    for modname in EMITTER_MODULES:
        if only and only not in modname:
            continue
        try:
            t = time.perf_counter()
            mod = importlib.import_module(f"qwen_learning.{modname}")
            imp_ms = (time.perf_counter() - t) * 1000
        except Exception as e:  # noqa: BLE001
            skipped.append(f"{modname}: import {repr(e)[:80]}")
            continue
        for fname, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ != mod.__name__ or not EMIT_NAME.match(fname):
                continue
            kw = callable_zero_arg(fn)
            if kw is None:
                skipped.append(f"{modname}.{fname}: needs required args")
                continue
            for arch in ARCHS:
                call = dict(kw)
                if "arch" in call:
                    call["arch"] = arch
                elif arch != "sm_120a":
                    continue  # arch-less emitter: measure once
                rec = {"module": modname, "fn": fname, "arch": arch if "arch" in call else "n/a"}
                try:
                    t = time.perf_counter()
                    ptx = fn(**call)
                    rec["emit_ms"] = round((time.perf_counter() - t) * 1000, 2)
                except Exception as e:  # noqa: BLE001
                    rec["emit_error"] = repr(e)[:140]
                    out.append(rec)
                    continue
                if not isinstance(ptx, str) or ".entry" not in ptx:
                    skipped.append(f"{modname}.{fname}: no .entry in output")
                    continue
                rec["ptx_bytes"] = len(ptx)
                rec["mix"] = ptx_mix(ptx)
                tgt = re.search(r"\.target\s+(sm_\d+\w*)", ptx)
                rec["ptx_target"] = tgt.group(1) if tgt else None
                if ptxas:
                    gpu = rec["ptx_target"] or "sm_120a"
                    # assemble for the requested arch (fall back to the declared target if it differs)
                    rec.update(run_ptxas(ptxas, ptx, gpu, tmp, f"{modname}.{fname}"))
                out.append(rec)
    return {"records": out, "skipped": skipped}


# ----------------------------------------------------------------------------- triton section (worker)
def triton_worker(out_json: str, ptxas: str | None) -> None:
    import triton  # noqa: F401
    from triton.compiler import ASTSource, compile as tcompile
    from triton.backends.compiler import GPUTarget
    import qwen_learning.blackwell_triton_kernels as K

    tmp = Path(tempfile.mkdtemp(prefix="sgl_audit_triton_"))
    results: list[dict] = []

    def build(name, fn, sig, cx, cc, num_warps=4, num_stages=3):
        src = ASTSource(fn=fn, signature=sig, constexprs=cx)
        t = time.perf_counter()
        ck = tcompile(src, target=GPUTarget("cuda", cc, 32), options={"num_warps": num_warps, "num_stages": num_stages})
        dt = (time.perf_counter() - t) * 1000
        ptx = ck.asm["ptx"]
        rec = {"kernel": name, "cc": cc, "num_warps": num_warps, "compile_ms": round(dt, 1), "cx": {k: str(v) for k, v in cx.items()},
               "mix": ptx_mix(ptx), "shared": getattr(ck.metadata, "shared", None)}
        for attr in ("n_regs", "n_spills"):
            if hasattr(ck, attr):
                try:
                    rec[attr] = getattr(ck, attr)
                except Exception:
                    pass
        if ptxas:
            rec.update(run_ptxas(ptxas, ptx, f"sm_{cc}a", tmp, f"{name}_{cc}_{num_warps}_{cx.get('BLOCK_M', '')}"))
        # main-loop static instruction count (instructions between the loop header and its back edge)
        lines = ptx.splitlines()
        hdr = next((i for i, l in enumerate(lines) if "Inner Loop Header" in l or "Loop Header" in l), None)
        if hdr is not None:
            back = next((j for j in range(hdr + 1, len(lines)) if re.search(r"bra\s+\$L__BB\d+_\d+", lines[j]) and
                         re.search(r"\$L__BB\d+_\d+", lines[hdr])
                         and re.search(r"\$L__BB\d+_\d+", lines[j]).group(0) == re.search(r"\$L__BB\d+_\d+", lines[hdr]).group(0)), None)
            body = lines[hdr:(back + 1) if back else None]
            rec["loop_ptx_instr"] = ptx_mix("\n".join(body))["instr"]
            rec["loop_mix"] = ptx_mix("\n".join(body))
        return rec

    sig2 = {"codes_ptr": "*i16", "row_scales_ptr": "*fp16", "x_rot_ptr": "*fp32", "u_tower_ptr": "*bf16", "z_tower_ptr": "*fp32",
            "bias_ptr": "*fp32", "y_ptr": "*fp32", "M": "i32", "b_per_row": "i32", "R": "i32", "shift_val": "fp32",
            "cubic_gamma": "fp32", "stride_cm": "i32", "stride_xb": "i32", "stride_um": "i32", "stride_zb": "i32",
            "stride_yb": "i32", "BLOCK_M": "constexpr", "BLOCK_R": "constexpr", "HAS_TOWER": "constexpr",
            "HAS_BIAS": "constexpr", "HAS_CUBIC": "constexpr"}
    sig1 = {"codes_u8_ptr": "*u8", "codebook_ptr": "*fp32", "row_scales_ptr": "*fp16", "x_rot_ptr": "*fp32", "u_tower_ptr": "*bf16",
            "z_tower_ptr": "*fp32", "bias_ptr": "*fp32", "y_ptr": "*fp32", "M": "i32", "b_per_row": "i32", "R": "i32",
            "stride_cm": "i32", "stride_xb": "i32", "stride_um": "i32", "stride_zb": "i32", "stride_yb": "i32",
            "BLOCK_M": "constexpr", "BLOCK_R": "constexpr", "HAS_TOWER": "constexpr", "HAS_BIAS": "constexpr"}
    sig16 = dict(sig2)
    sig16.pop("stride_cm")
    sig16 = {("packed_b3_ptr" if k == "codes_ptr" else k): ("*u8" if k == "codes_ptr" else v) for k, v in sig16.items()}
    try:
        for cc in (120, 121):
            for bm, nw in ((32, 4), (64, 4), (128, 4), (64, 8), (128, 8), (256, 8)):
                cx = {"BLOCK_M": bm, "BLOCK_R": 16, "HAS_TOWER": False, "HAS_BIAS": False, "HAS_CUBIC": False}
                results.append(build("e8_2bit_gemv", K._triton_e8_2bit_gemv_kernel, sig2, cx, cc, nw))
        for bm, nw in ((64, 4), (128, 4)):
            cx = {"BLOCK_M": bm, "BLOCK_R": 16, "HAS_TOWER": False, "HAS_BIAS": False}
            results.append(build("e8_1bit_lut256_gemv", K._triton_e8_1bit_gemv_kernel, sig1, cx, 120, nw))
        cx = {"BLOCK_M": 64, "BLOCK_R": 16, "HAS_TOWER": False, "HAS_BIAS": False, "HAS_CUBIC": False}
        results.append(build("e8_1p6bit_gemv", K._triton_e8_1p6bit_gemv_kernel, sig16, cx, 120, 4))
    except Exception as e:  # noqa: BLE001
        results.append({"error": repr(e)[:300]})
    Path(out_json).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")


def section_triton(ptxas: str | None, out: Path) -> dict:
    py = Path(sys.executable)
    try:
        import triton  # noqa: F401
    except Exception:
        if VENV_PY.exists():
            py = VENV_PY
        else:
            return {"skipped": "triton not importable and venv python not found"}
    tj = out / "triton_worker.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", TRITON_DEFAULT_FP_FUSION="1")
    cmd = [str(py), "-B", str(Path(__file__).resolve()), "--triton-worker", str(tj)]
    if ptxas:
        cmd += ["--ptxas", ptxas]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    if not tj.exists():
        return {"error": (p.stderr or p.stdout)[-600:]}
    recs = json.loads(tj.read_text(encoding="utf-8"))
    # roofline: instructions per weight vs balanced budget
    bw_w_per_s = HBM_GBPS * 1e9 / 0.25            # 2-bit weights per second at memory roofline
    lane_ips = SMS * LANES_PER_SM * CLOCK_GHZ * 1e9
    for r in recs:
        if r.get("kernel") == "e8_2bit_gemv" and "loop_ptx_instr" in r:
            bm, nw = int(r["cx"]["BLOCK_M"]), int(r["num_warps"])
            # one loop iteration decodes BLOCK_M rows x 8 weights; every thread of the CTA executes loop_ptx_instr
            thread_instr = r["loop_ptx_instr"] * nw * 32
            r["ptx_instr_per_weight"] = round(thread_instr / (bm * 8), 2)
            r["alu_budget_instr_per_weight_at_hbm_roofline"] = round(lane_ips / bw_w_per_s, 2)
            r["alu_bound_slowdown_vs_hbm_roofline_x"] = round(r["ptx_instr_per_weight"] / r["alu_budget_instr_per_weight_at_hbm_roofline"], 2)
    return {"records": recs, "python": str(py), "stderr_tail": p.stderr[-200:]}


# ----------------------------------------------------------------------------- driver
def render_md(res: dict) -> str:
    L = ["# sigil_codegen_audit summary", ""]
    s = res.get("sigil")
    if s:
        fp = s["fusion_probe"]
        L += [f"- SIGIL fusion probe: {fp['n_chains']} distinct chains -> {fp['n_distinct_ptx']} distinct PTX bodies",
              f"- optimize_sigil_with_egraph wired into compile path: {s['optimizer_wired_into_compile']}",
              f"- generic fallback has row reduction/barrier: {s['generic_fallback_has_row_reduction']}", ""]
    e = res.get("emitters")
    if e:
        L += ["| module.fn | arch | regs | spill st/ld | smem | instr | ld<=2B | ld>=16B | ld total | f32 math | packed f16x2 | cp.async | mma | ptxas ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in e["records"]:
            if "mix" not in r:
                continue
            m = r["mix"]
            L.append(f"| {r['module']}.{r['fn']} | {r['arch']} | {r.get('regs','-')} | {r.get('spill_st','-')}/{r.get('spill_ld','-')} | "
                     f"{r.get('smem','-')} | {m['instr']} | {m['ld_global_le2B']} | {m['ld_global_ge16B']} | {m['ld_global_total']} | "
                     f"{m['f32_math']} | {m['packed_f16x2']} | {m['cp_async']} | {m['mma']} | {r.get('ptxas_ms','-')} |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", choices=["sigil", "emitters", "triton", "all"], default="all")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--only", default=None, help="substring filter on emitter module name")
    ap.add_argument("--ptxas", default=None)
    ap.add_argument("--triton-worker", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    ptxas = a.ptxas or find_ptxas()
    if a.triton_worker:
        triton_worker(a.triton_worker, ptxas)
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="sgl_audit_", dir=str(out)))
    res: dict = {"ptxas": ptxas, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0]}
    if ptxas:
        v = subprocess.run([ptxas, "--version"], capture_output=True, text=True)
        res["ptxas_version"] = (v.stdout.strip().splitlines() or ["?"])[-2:]
    if a.section in ("sigil", "all"):
        res["sigil"] = section_sigil(ptxas, tmp)
    if a.section in ("emitters", "all"):
        res["emitters"] = section_emitters(ptxas, tmp, a.only)
    if a.section in ("triton", "all"):
        res["triton"] = section_triton(ptxas, out)
    (out / "sigil_codegen_audit.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (out / "sigil_codegen_audit.md").write_text(render_md(res), encoding="utf-8")
    print(f"wrote {out / 'sigil_codegen_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
