"""Tests for native/taurus_sgl.c standalone zero-Python/zero-Torch/zero-cudart C11 binary.

Validates:
  1. Strict LF (CR=0) hygiene, zero unregistered HELIX_* env vars, zero forbidden headers/libs.
  2. Zero-CUDA-Runtime HAL (`TaurusDeviceVTable`) with pluggable non-NVIDIA backends and
     minimal dynamic `dlopen("libcuda.so.1")` / `LoadLibraryA("nvcuda.dll")` entry points.
  3. Exact binary wire compatibility with `qwen_learning.sigil_lang_runtime` `SGB1` sealed
     bytecode and HuggingFace `.safetensors` mmap format.
  4. Live C11 compile + CPU-only execution (`--self-test`, `--bench`, Python-sealed `.sgb`
     interoperability, 1-bit tamper rejection, `.safetensors` mmap, and `ldd` audit on POSIX)
     whenever `gcc` is present on PATH.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
NATIVE_DIR = REPO_ROOT / "native"
C_SRC = NATIVE_DIR / "taurus_sgl.c"
MAKEFILE = NATIVE_DIR / "Makefile"
TEST_FILE = Path(__file__).resolve()


def _cpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["SIGIL_FORCE_CPU"] = "1"
    return env


def test_files_exist_and_strict_lf_hygiene() -> None:
    for path in (C_SRC, MAKEFILE, TEST_FILE):
        assert path.exists(), f"Missing owned file: {path}"
        raw = path.read_bytes()
        assert b"\r" not in raw, f"{path.name} must be strict LF (CR=0)"
        assert raw.endswith(b"\n"), f"{path.name} must end with LF"


def test_zero_python_torch_cudart_and_no_helix_env_vars() -> None:
    c_text = C_SRC.read_text(encoding="utf-8")
    mk_text = MAKEFILE.read_text(encoding="utf-8")

    forbidden_includes = (
        "#include <Python.h>",
        '#include "Python.h"',
        "#include <torch/",
        "#include <cuda.h>",
        "#include <cuda_runtime.h>",
        "#include <zlib.h>",
        "#include <openssl/",
    )
    for inc in forbidden_includes:
        assert inc not in c_text, f"Forbidden dependency header found: {inc}"

    for forbidden_flag in ("-lpython", "-ltorch", "-lcudart", "-lcuda", "-lz", "-lcrypto"):
        assert forbidden_flag not in mk_text, f"Forbidden linker flag in Makefile: {forbidden_flag}"

    assert "-ldl" in mk_text and "-lm" in mk_text
    assert "-std=c11" in mk_text

    # Zero unregistered HELIX_* environment variables referenced via getenv()
    helix_getenv = re.findall(r'getenv\s*\(\s*"HELIX_[^"]*"\s*\)', c_text)
    assert helix_getenv == [], f"Unregistered HELIX_* env vars in C source: {helix_getenv}"


def test_hal_vtable_and_minimal_cuda_driver_symbols() -> None:
    c_text = C_SRC.read_text(encoding="utf-8")

    # Pluggable hardware abstraction vtable supporting non-NVIDIA backends
    assert "typedef struct TaurusDeviceVTable" in c_text
    for backend in ("cuda-driver-hal", "vulkan-spirv", "drm-ioctl", "cpu-mirror"):
        assert f'"{backend}"' in c_text, f"Missing HAL backend: {backend}"

    # Dynamic loader paths for Linux and Windows
    assert 'dlopen("libcuda.so.1"' in c_text
    assert 'LoadLibraryA("nvcuda.dll")' in c_text

    # Minimal GPU driver entry points dynamically resolved (zero libcudart!)
    required_syms = (
        "cuInit",
        "cuDeviceGet",
        "cuCtxCreate",
        "cuMemAlloc",
        "cuMemHostAlloc",
        "cuMemHostGetDevicePointer",
        "cuModuleLoadData",
        "cuModuleGetFunction",
        "cuLaunchKernel",
        "cuStreamCreate",
        "cuStreamSynchronize",
        "cuGraphCreate",
        "cuGraphLaunch",
    )
    for sym in required_syms:
        assert f'"{sym}' in c_text, f"Missing dynamically resolved CUDA driver symbol: {sym}"


def test_sgb1_wire_format_safetensors_and_receipt_contract() -> None:
    from qwen_learning.sigil_lang_runtime import (
        SGB_FLAG_COMPRESSED,
        SGB_FLAG_HAS_CUBINS,
        SGB_FLAG_OBFUSCATED,
        SGB_MAGIC,
        SGB_VERSION,
        SIGIL_PIPE_BYTECODE,
    )

    c_text = C_SRC.read_text(encoding="utf-8")

    # Wire format parity with Python SIGIL runtime
    assert SGB_MAGIC == b"SGB1"
    assert SGB_VERSION == 1
    assert SGB_FLAG_OBFUSCATED == 1
    assert SGB_FLAG_COMPRESSED == 2
    assert SGB_FLAG_HAS_CUBINS == 4
    assert SIGIL_PIPE_BYTECODE == 0x0F

    assert "#define SGB_HEADER_BYTES 60u" in c_text
    assert '"SIGIL-SGB1-MASK:"' in c_text
    assert '"SIGIL-KID:"' in c_text
    assert "zlib_inflate(" in c_text
    assert "sha256_once(" in c_text

    # Native zero-copy .safetensors mmap + Tier-2 UVA
    assert "safetensors_mmap_open(" in c_text
    assert "safetensors_bind_uva(" in c_text
    assert "mmap(" in c_text

    # All 3 Blackwell SIGIL kernels + POSIX socket probe + JSON receipt keys
    for token in (
        "sgl_resid_rmsnorm_pdl",
        "sgl_uva_fp8_gemv",
        "sgl_12plus1_shortcut",
        "taurus_sigil_12plus1_fold_f32",
        "--serve-once",
        "--probe-socket",
        r'\"binary_size_kb\"',
        r'\"ldd_has_python\"',
        r'\"ldd_has_torch\"',
        r'\"ldd_has_cudart\"',
        r'\"elapsed_us\"',
        r'\"tokens_per_sec\"',
        r'\"max_abs_err\"',
        r'\"physical_vram_bytes\"',
        r'\"uva_virtual_bytes\"',
    ):
        assert token in c_text, f"Missing required contract token in taurus_sgl.c: {token}"


def test_compile_and_run_native_binary_cpu_and_sgb_interop(tmp_path: Path) -> None:
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available on PATH; native compile/run verified on Spark GB10")

    exe = tmp_path / ("taurus_sgl.exe" if os.name == "nt" else "taurus_sgl")
    cmd = [gcc, "-O3", "-std=c11", "-Wall", "-Wextra", "-Wno-unused-function", str(C_SRC)]
    if os.name != "nt":
        cmd.append("-ldl")
    cmd.extend(["-lm", "-o", str(exe)])

    build = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert build.returncode == 0, f"gcc failed:\nstdout={build.stdout}\nstderr={build.stderr}"
    assert exe.exists() and exe.stat().st_size > 0

    # On POSIX, verify ldd has ZERO python, torch, or cudart!
    if os.name != "nt" and shutil.which("ldd"):
        ldd_out = subprocess.check_output(["ldd", str(exe)], text=True)
        low = ldd_out.lower()
        assert "python" not in low, f"Unexpected python dep in ldd:\n{ldd_out}"
        assert "torch" not in low, f"Unexpected torch dep in ldd:\n{ldd_out}"
        assert "cudart" not in low, f"Unexpected cudart dep in ldd:\n{ldd_out}"

    # 1. Run built-in --self-test strictly on CPU mirror (never runs GPU on Windows host!)
    res = subprocess.run(
        [str(exe), "--self-test", "--cpu", "--iters", "5"],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        check=False,
    )
    assert res.returncode == 0, f"self-test failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    data = json.loads(res.stdout)
    assert data["status"] == "ok"
    assert data["binary_size_kb"] > 0
    assert data["ldd_has_python"] is False
    assert data["ldd_has_torch"] is False
    assert data["ldd_has_cudart"] is False
    assert data["selftest"]["sha256_nist_ok"] is True
    assert data["selftest"]["zlib_inflate_ok"] is True
    assert data["selftest"]["sgb_tamper_rejected"] is True
    assert data["selftest"]["vtable_hal_ok"] is True
    assert data["safetensors_tensors"] == 2
    assert data["safetensors_mmap_bytes"] > 0
    assert data["physical_vram_bytes"] == 0
    assert data["uva_virtual_bytes"] > 0
    assert data["max_abs_err"] <= 1e-5
    for kname in ("sgl_resid_rmsnorm_pdl", "sgl_uva_fp8_gemv", "sgl_12plus1_shortcut"):
        assert data["kernels"][kname]["passed"] is True

    # 2. Cross-language SGB1 compatibility: seal in Python (zlib + SHA-256 CTR + seal), unseal in C!
    from qwen_learning.sigil_lang_runtime import (
        SIGIL_SRC_OUTLIER_12PLUS1,
        SIGIL_SRC_RESID_RMSNORM_PDL,
        SIGIL_SRC_UVA_FP8_GEMV_SM121,
        seal_sigil_bytecode,
    )

    sgl_src = "\n".join(
        (SIGIL_SRC_RESID_RMSNORM_PDL, SIGIL_SRC_UVA_FP8_GEMV_SM121, SIGIL_SRC_OUTLIER_12PLUS1)
    )
    sgb_bytes = seal_sigil_bytecode(sgl_src, include_cubins=False)
    sgb_file = tmp_path / "interop.sgb"
    sgb_file.write_bytes(sgb_bytes)

    # Build an explicit .safetensors file with matching CPU benchmark dimensions (128x256)
    m_dim, k_dim = 128, 256
    w_bytes = bytes((i * 17) & 0x3F for i in range(m_dim * k_dim))
    s_bytes = struct.pack(f"<{m_dim}f", *([0.01] * m_dim))
    hdr_json = json.dumps(
        {
            "__metadata__": {"source": "pytest"},
            "w_fp8": {"dtype": "F8_E4M3", "shape": [m_dim, k_dim], "data_offsets": [0, len(w_bytes)]},
            "scales": {
                "dtype": "F32",
                "shape": [m_dim],
                "data_offsets": [len(w_bytes), len(w_bytes) + len(s_bytes)],
            },
        }
    ).encode("utf-8")
    st_file = tmp_path / "weights.safetensors"
    st_file.write_bytes(struct.pack("<Q", len(hdr_json)) + hdr_json + w_bytes + s_bytes)

    res2 = subprocess.run(
        [
            str(exe),
            "--sgb",
            str(sgb_file),
            "--safetensors",
            str(st_file),
            "--bench",
            "--cpu",
            "--iters",
            "5",
        ],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        check=False,
    )
    assert res2.returncode == 0, f"interop bench failed:\nstdout={res2.stdout}\nstderr={res2.stderr}"
    data2 = json.loads(res2.stdout)
    assert data2["status"] == "ok"
    assert data2["sgb_verified"] is True
    assert data2["sgb_kernels"] == 3
    assert data2["safetensors_tensors"] == 2
    assert data2["safetensors_mmap_bytes"] == st_file.stat().st_size
    assert data2["tokens_per_sec"] > 0

    # 3. Tamper 1 bit of the Python-sealed .sgb and verify C11 rejects it!
    tampered = bytearray(sgb_bytes)
    tampered[-1] ^= 0x01
    bad_sgb = tmp_path / "tampered.sgb"
    bad_sgb.write_bytes(bytes(tampered))
    res_bad = subprocess.run(
        [str(exe), "--sgb", str(bad_sgb), "--bench", "--cpu"],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        check=False,
    )
    assert res_bad.returncode != 0
    bad_data = json.loads(res_bad.stdout)
    assert bad_data["status"] == "error"
    assert bad_data["sgb_verified"] is False
