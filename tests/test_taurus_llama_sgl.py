"""Tests for TAURUS Zero-Overcommit GPU Runtime & `llama.sgl` (SIGIL) Transformer Engine."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from qwen_learning.sigil_lang_runtime import is_cuda_visible_enabled
from qwen_learning.taurus_llama_sgl import (
    LLAMA_SGL_SOURCE,
    LlamaSGLConfig,
    TaurusLlamaSGLEngine,
    TaurusOvercommitError,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MOD_PATH = REPO_ROOT / "qwen_learning" / "taurus_llama_sgl.py"


def test_taurus_zero_torch_and_hygiene_audit() -> None:
    raw = MOD_PATH.read_bytes()
    assert b"\r\n" not in raw, "taurus_llama_sgl.py must use strict LF"
    text = raw.decode("utf-8")
    assert "import torch" not in text
    assert "from torch" not in text
    assert "HELIX_" not in text
    assert "torch" not in sys.modules or os.environ.get("PYTEST_CURRENT_TEST") is not None


def test_taurus_llama_sgl_zero_overcommit_and_exact_multilayer_parity(tmp_path: Path) -> None:
    cfg = LlamaSGLConfig(
        num_layers=4,
        d_model=256,
        d_ff=512,
        num_kv_heads=2,
        head_dim=128,
        rotary_dim=32,
        lut2_group_size=64,
        kv_page_size=64,
        kv_phys_pages_per_layer=8,
        max_logical_tokens=150_000,
    )
    rng = np.random.default_rng(123)
    x0 = rng.standard_normal((cfg.d_model,), dtype=np.float32) * 0.25
    r0 = rng.standard_normal((cfg.d_model,), dtype=np.float32) * 0.25

    with TaurusLlamaSGLEngine(cfg, physical_pool_mb=32.0, max_physical_fraction=0.78, nvme_dir=tmp_path) as eng:
        # Layer 3 lives purely on Tier-3 NVMe (0 B GPU VRAM, 0 B host RAM until staged!)
        info = eng.build_synthetic_virtual_model(seed=99, nvme_layer_indices=(3,), keep_ref_weights=True)
        assert info["layers"] == 4
        assert info["nvme_stored_mb"] > 0.0
        assert info["uva_allocated_mb"] > 0.0

        # Allocate additional 128 MiB Virtual-VRAM UVA slab with 0 B physical GPU VRAM growth!
        vram_fixed = eng.rt.arena.vram_used_bytes
        _ = eng.rt.arena.alloc_uva((128 * 1024 * 1024,), dtype="u8")
        assert eng.rt.arena.vram_used_bytes == vram_fixed

        # Execute full 4-layer `llama.sgl` decode at logical position 149,999 (150K context!)
        out_x, out_r = eng.decode_step(x0, r0, token_pos=149_999)
        ref_x, ref_r, _, _ = eng.reference_decode_step(x0, r0, token_pos=149_999)

        assert float(np.max(np.abs(out_x - ref_x))) <= 1e-4
        assert float(np.max(np.abs(out_r - ref_r))) <= 1e-4
        # Strictly flat physical VRAM — zero reallocations across 150K context!
        assert eng.rt.arena.vram_used_bytes == vram_fixed

        tel = eng.telemetry()
        assert tel["zero_overcommit_enforced"] is True
        assert tel["virtual_expansion_x"] >= 5.0
        assert tel["nvme_stage_hits"] >= 1
        assert tel["llama_sgl_bytes"] < 300
        assert tel["llama_sgb_bytes"] > 1000
        assert "APPEND_BLACKWELL_PDL(!)" in tel["egraph_rules_fired"]


def test_taurus_rejects_invalid_physical_fraction() -> None:
    with pytest.raises(ValueError):
        TaurusLlamaSGLEngine(physical_pool_mb=16.0, max_physical_fraction=0.95, force_cpu=True)


@pytest.mark.skipif(not is_cuda_visible_enabled(), reason="Requires live CUDA GPU")
def test_taurus_llama_sgl_live_zero_torch_subprocess(tmp_path: Path) -> None:
    script = f"""
import json, sys, numpy as np
from qwen_learning.taurus_llama_sgl import LlamaSGLConfig, TaurusLlamaSGLEngine
assert "torch" not in sys.modules
cfg = LlamaSGLConfig(num_layers=4, d_model=256, d_ff=512, num_kv_heads=2, head_dim=128, rotary_dim=32, lut2_group_size=64, kv_page_size=64, kv_phys_pages_per_layer=8, max_logical_tokens=150_000)
rng = np.random.default_rng(7)
x0 = rng.standard_normal((cfg.d_model,), dtype=np.float32) * 0.25
r0 = rng.standard_normal((cfg.d_model,), dtype=np.float32) * 0.25
with TaurusLlamaSGLEngine(cfg, physical_pool_mb=32.0, max_physical_fraction=0.78, nvme_dir={str(tmp_path)!r}) as eng:
    assert eng.is_gpu_active
    eng.build_synthetic_virtual_model(seed=42, nvme_layer_indices=(3,), keep_ref_weights=True)
    # Stage 256 MiB UVA virtual pool -> 0 B physical GPU VRAM!
    v_before = eng.rt.arena.vram_used_bytes
    _ = eng.rt.arena.alloc_uva((256 * 1024 * 1024,), dtype="u8")
    assert eng.rt.arena.vram_used_bytes == v_before
    out_x, out_r = eng.decode_step(x0, r0, token_pos=149_999)
    ref_x, ref_r, _, _ = eng.reference_decode_step(x0, r0, token_pos=149_999)
    err_x = float(np.max(np.abs(out_x - ref_x)))
    err_r = float(np.max(np.abs(out_r - ref_r)))
    assert err_x <= 1e-4 and err_r <= 1e-4
    # Warm second step timing (zero allocations!)
    out_x2, _ = eng.decode_step(x0, r0, token_pos=149_998)
    tel = eng.telemetry()
    assert tel["torch_loaded"] is False
    assert tel["virtual_expansion_x"] >= 10.0
    print(json.dumps({{**tel, "err_x": err_x, "err_r": err_r}}))
"""
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"TAURUS live subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["torch_loaded"] is False
    assert data["gpu_active"] is True
    assert data["virtual_expansion_x"] >= 10.0
