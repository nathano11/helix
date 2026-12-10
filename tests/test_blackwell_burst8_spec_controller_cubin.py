"""Wave 45E Tests: Zero-Sync Blackwell Burst-8 GPU Decode & Tree-Spec Loop Controller `.cubin`.

Covers BOTH pure-CPU (`CUDA_VISIBLE_DEVICES=""`) AND live RTX 5090 CUDA (`< 512 MiB` VRAM):
  1. Lazy imports (`torch` / `triton` / `transformers` never eagerly imported), strict LF
     (`CR=0`), zero unregistered `HELIX_*` env vars, dual-arch (`sm_120a` + `sm_121a`)
     `ptxas -v` `0 B` spill verification.
  2. 100.0% bit-exact parity vs single-step CPU-synced reference for BOTH:
       - Mode A: Burst-8 B=1 Greedy & Stochastic (top-k/top-p + repetition penalty) across
         64 tokens AND mid-burst EOS at steps 0, 3, 7, and multi-burst EOS at step 27.
       - Mode B: Zero-Sync Multi-Round Wave 44C Tree-Verify + KV-Compaction Commit across
         0-accept, partial-accept, full-accept, greedy & stochastic Leviathan/Chen, and
         mid-burst EOS (proving zero KV cache corruption past EOS!).
  3. CUDAGraph 32-step replay invariance with input mutation + output poisoning for BOTH
     B=1 Burst-8 AND Wave 44C Tree-Verify+Commit graphs.
  4. Real Windows WDDM 64-token wall-clock speedup (`Burst-8` vs `Burst-1`) + `sync_reduction_x >= 7.5x`
     (`8.0x` exact) strictly under `< 512 MiB` VRAM.
  5. Between-request auto-warmstart coordinator (`maybe_trigger_between_request_warmstarts`)
     for real Wave 43B `eagle_spectral_warmstart` (`>= 64` samples) & real Wave 44A
     `precond_lmhead_bnb` (`>= 16` RMS samples), plus `attach_to_qwen4_runtime` & JSON telemetry.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

try:
    import pytest
except ImportError:
    class _SkipException(Exception):
        pass

    class _RaisesCtx:
        def __init__(self, exc_type: type[BaseException]) -> None:
            self._exc_type = exc_type

        def __enter__(self) -> None:
            return None

        def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> bool:
            if exc_type is None:
                raise AssertionError(f"Expected {self._exc_type.__name__} to be raised")
            return issubclass(exc_type, self._exc_type)

    class _PytestShim:
        class mark:
            @staticmethod
            def skipif(cond: bool, reason: str = "") -> Any:
                def _dec(fn: Any) -> Any:
                    fn._skip_cond = bool(cond)
                    fn._skip_reason = reason
                    return fn

                return _dec

        @staticmethod
        def raises(exc_type: type[BaseException]) -> _RaisesCtx:
            return _RaisesCtx(exc_type)

    pytest = _PytestShim()  # type: ignore[assignment]

from qwen_learning.blackwell_burst8_spec_controller_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    AUTO_STEP_SENTINEL,
    BURST8_CONTROL_KERNEL_NAME,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    BlackwellBurst8SpecLoopController,
    Burst8SpecDeviceState,
    attach_to_qwen4_runtime,
    discover_ptxas,
    emit_burst8_decode_control_step_ptx,
    is_cuda_visible_env_enabled,
    maybe_trigger_between_request_warmstarts,
    ref_burst8_decode_control_step_i32,
    select_hardware_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_burst8_spec_controller_cubin.py"
TEST_PATH = Path(__file__).resolve()


def _has_cuda() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_ptxas() -> bool:
    try:
        discover_ptxas()
        return True
    except Exception:
        return False


# =============================================================================
# Section 1: Hygiene, Lazy Imports, Profiles & Dual-Arch Zero-Spill Assembly
# =============================================================================
def test_lazy_imports_lf_line_endings_and_zero_unregistered_helix_env() -> None:
    """Module must keep `torch`/`triton`/`transformers` lazy, strict LF (`CR=0`), and 0 `HELIX_*` env vars."""
    code = (
        "import sys; "
        "import qwen_learning.blackwell_burst8_spec_controller_cubin as m; "
        "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
        "assert not bad, f'Eager heavy imports found: {bad}'; "
        "assert m.BURST8_CONTROL_KERNEL_NAME == 'hlx_burst8_decode_control_step_i32'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import subprocess failed: {proc.stderr}"

    mod_raw = MODULE_PATH.read_bytes()
    test_raw = TEST_PATH.read_bytes()
    assert b"\r" not in mod_raw, "CR bytes found in blackwell_burst8_spec_controller_cubin.py"
    assert b"\r" not in test_raw, "CR bytes found in test_blackwell_burst8_spec_controller_cubin.py"

    mod_text = mod_raw.decode("utf-8")
    assert "HELIX_" not in mod_text, "Unexpected unregistered HELIX_* environment variable in module!"


def test_hardware_profiles_and_arch_selection() -> None:
    """Verify RTX 5090 (`sm_120a`) vs DGX Spark (`sm_121a`) profiles and validation."""
    p5090 = select_hardware_profile("sm_120a")
    assert p5090 == PROFILE_RTX5090
    assert p5090.arch == ARCH_RTX5090
    assert p5090.ptx_version == "8.7"

    pspark = select_hardware_profile("sm_121a")
    assert pspark == PROFILE_DGX_SPARK
    assert pspark.arch == ARCH_DGX_SPARK
    assert pspark.ptx_version == "8.8"

    assert select_hardware_profile("5090") == PROFILE_RTX5090
    assert select_hardware_profile("gb10") == PROFILE_DGX_SPARK
    with pytest.raises(ValueError):
        select_hardware_profile("sm_999_invalid")


@pytest.mark.skipif(not _has_ptxas(), reason="ptxas binary not available")
def test_dual_arch_ptxas_zero_spill_sm120a_and_sm121a() -> None:
    """Prove `0 B` local memory / stack / spill on BOTH `sm_120a` (8.7) AND `sm_121a` (8.8) via `ptxas -v`."""
    ptx_120 = emit_burst8_decode_control_step_ptx(arch=ARCH_RTX5090)
    ptx_121 = emit_burst8_decode_control_step_ptx(arch=ARCH_DGX_SPARK)
    assert ".version 8.7" in ptx_120 and ".target sm_120a" in ptx_120
    assert ".version 8.8" in ptx_121 and ".target sm_121a" in ptx_121

    ctrl = BlackwellBurst8SpecLoopController(strict_zero_spill=True)
    dual = ctrl.compile_dual_arch(enforce_zero_spill=True, use_cache=False)

    for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
        art = dual[arch]
        assert art.kernel_name == BURST8_CONTROL_KERNEL_NAME
        assert art.arch == arch
        assert art.elf_class == 2  # ELFCLASS64
        assert art.elf_machine == 190  # EM_CUDA
        assert art.cubin_size_bytes > 0
        assert art.stats.registers > 0
        assert art.stats.smem_bytes == 0
        assert art.stats.lmem_bytes == 0
        assert art.stats.stack_frame_bytes == 0
        assert art.stats.spill_store_bytes == 0
        assert art.stats.spill_load_bytes == 0
        assert art.stats.zero_spill is True

    tel = ctrl.telemetry()
    assert tel["zero_spill_verified"] is True
    assert f"{BURST8_CONTROL_KERNEL_NAME}:{ARCH_RTX5090}" in tel["compiled_kernels"]
    assert f"{BURST8_CONTROL_KERNEL_NAME}:{ARCH_DGX_SPARK}" in tel["compiled_kernels"]


# =============================================================================
# Section 2: CPU Functional Parity & Warmstart / Runtime Integration Tests
# =============================================================================
def _build_deterministic_b1_logits_table(
    torch_mod: Any,
    *,
    num_steps: int,
    vocab_size: int,
    eos_id: int,
    eos_at_step: int | None = None,
    seed: int = 1234,
    dtype: Any = None,
    device: Any = "cpu",
) -> tuple[Any, list[int]]:
    """Build deterministic `[num_steps, vocab_size]` logits with known argmax sequence & optional EOS."""
    g = torch_mod.Generator(device="cpu")
    g.manual_seed(seed)
    base = torch_mod.randn((num_steps, vocab_size), generator=g, dtype=torch_mod.float32) * 0.25
    # Pick distinct non-EOS winning tokens, placing EOS at `eos_at_step` if specified
    expected_argmax: list[int] = []
    for s in range(num_steps):
        if eos_at_step is not None and s == eos_at_step:
            tok = eos_id
        else:
            tok = (17 + s * 31) % (vocab_size - 4)
            if tok == eos_id:
                tok = (tok + 3) % (vocab_size - 4)
        base[s, tok] = 12.0
        expected_argmax.append(tok)
    dt = dtype if dtype is not None else torch_mod.float32
    return base.to(device=device, dtype=dt).contiguous(), expected_argmax


def _run_single_step_cpu_b1_reference(
    logits_table: Any,
    *,
    start_kv_pos: int,
    eos_ids: set[int],
    temperature: float = 0.0,
    top_k: int = 64,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    rng_seed: int = 0,
    rng_offset: int = 0,
    prompt_token_ids: list[int] | None = None,
    include_eos: bool = True,
) -> tuple[list[int], int, bool, int | None]:
    """Ground-truth single-step CPU-synced reference matching Wave 38F exact semantics."""
    import torch
    from qwen_learning.blackwell_gpu_sampler_cubin import (
        ref_fused_reppen_argmax_stop_f32,
        ref_fused_topp_philox_sample_f32,
    )

    recent_cap = 256
    recent = torch.full((recent_cap,), -1, dtype=torch.int32)
    tail = list(prompt_token_ids or [])[-recent_cap:]
    if tail:
        recent[: len(tail)] = torch.tensor(tail, dtype=torch.int32)
    st = torch.tensor([0, len(tail) % recent_cap, len(tail), 0], dtype=torch.int32)

    emitted: list[int] = []
    kv_pos = int(start_kv_pos)
    stopped = False
    stop_tok: int | None = None
    table_cpu = logits_table.detach().to("cpu").clone()

    for s in range(int(table_cpu.shape[0])):
        row = table_cpu[s].clone()
        if temperature <= 1e-6:
            tok, _ = ref_fused_reppen_argmax_stop_f32(
                row,
                recent_ids=recent,
                state=st,
                repetition_penalty=repetition_penalty,
                update_recent=True,
                in_place=True,
            )
        else:
            tok, _ = ref_fused_topp_philox_sample_f32(
                row,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                rng_seed=rng_seed,
                rng_offset=rng_offset,
                recent_ids=recent,
                state=st,
                repetition_penalty=repetition_penalty,
                update_recent=True,
                in_place=True,
            )
        tok_i = int(tok)
        if tok_i in eos_ids:
            if include_eos:
                emitted.append(tok_i)
                kv_pos += 1
            stopped = True
            stop_tok = tok_i
            break
        emitted.append(tok_i)
        kv_pos += 1
    return emitted, kv_pos, stopped, stop_tok


def _build_spec_tree_round(
    torch_mod: Any,
    *,
    accept_drafts: int,
    base_token: int,
    eos_id: int,
    eos_at_pos: int | None = None,
    tree_size: int = 16,
    max_depth: int = 4,
    h_kv: int = 2,
    head_dim: int = 64,
    seed: int = 100,
    device: Any = "cpu",
    stochastic_mode: bool = False,
) -> dict[str, Any]:
    """Build one synthetic speculative tree round with controlled 0/partial/full acceptance & optional EOS.

    Balanced binary tree of size `tree_size`, winning branch follows `0 -> 1 -> 3 -> 7 -> 15`.
    `accept_drafts` in `[0, max_depth]` controls exact greedy/pre-extracted acceptance depth!
    """
    parents = [-1] + [(i - 1) // 2 for i in range(1, tree_size)]
    path = [0]
    cur = 0
    for _ in range(max_depth):
        nxt = 2 * cur + 1
        if nxt < tree_size:
            path.append(nxt)
            cur = nxt
    assert accept_drafts <= len(path) - 1

    draft_tokens = [base_token + i * 7 for i in range(tree_size)]
    top1_ids = [base_token + 900 + i for i in range(tree_size)]
    bonus_tokens = [base_token + 500 + i for i in range(tree_size)]
    draft_probs = [0.5] * tree_size
    target_draft_probs = [0.0] * tree_size  # Default reject unless on accepted path

    for d in range(accept_drafts):
        p_node = path[d]
        c_node = path[d + 1]
        if eos_at_pos is not None and d == eos_at_pos:
            draft_tokens[c_node] = eos_id
        top1_ids[p_node] = draft_tokens[c_node]
        # p_target >= q_draft -> acceptance prob = 1.0 in stochastic pre-extracted mode too!
        target_draft_probs[c_node] = 0.9

    # Terminal node emits bonus token (possibly EOS)
    term_node = path[accept_drafts]
    if eos_at_pos is not None and eos_at_pos == accept_drafts:
        top1_ids[term_node] = eos_id
        bonus_tokens[term_node] = eos_id
    else:
        bonus_tokens[term_node] = top1_ids[term_node]
        # Ensure terminal node's children are rejected in stochastic mode
        for c in range(1, tree_size):
            if parents[c] == term_node:
                target_draft_probs[c] = 0.0

    g = torch_mod.Generator(device="cpu")
    g.manual_seed(seed)
    k_tree = torch_mod.randn((tree_size, h_kv, head_dim), generator=g, dtype=torch_mod.float32).to(
        device=device, dtype=torch_mod.bfloat16
    )
    v_tree = torch_mod.randn((tree_size, h_kv, head_dim), generator=g, dtype=torch_mod.float32).to(
        device=device, dtype=torch_mod.bfloat16
    )

    spec: dict[str, Any] = {
        "parent_idx": torch_mod.tensor(parents, dtype=torch_mod.int32, device=device),
        "draft_tokens": torch_mod.tensor(draft_tokens, dtype=torch_mod.int32, device=device),
        "target_top1_ids": torch_mod.tensor(top1_ids, dtype=torch_mod.int32, device=device),
        "bonus_tokens": torch_mod.tensor(bonus_tokens, dtype=torch_mod.int32, device=device),
        "draft_probs": torch_mod.tensor(draft_probs, dtype=torch_mod.float32, device=device),
        "target_draft_probs": torch_mod.tensor(target_draft_probs, dtype=torch_mod.float32, device=device),
        "k_tree": k_tree,
        "v_tree": v_tree,
        "max_depth": max_depth,
    }
    if stochastic_mode:
        spec["temperature"] = 0.8
        spec["greedy"] = False
    return spec


def _run_single_round_cpu_tree_reference(
    rounds: list[dict[str, Any]],
    *,
    start_kv_pos: int,
    eos_ids: list[int],
    max_seq: int,
    h_kv: int,
    head_dim: int,
    rng_seed: int = 777,
    rng_offset_stride: int = 64,
) -> tuple[list[int], int, bool, int | None, Any, Any]:
    """Single-round CPU-synced Wave 44C reference for exact token, kv_pos & KV-cache parity."""
    import torch
    from qwen_learning.blackwell_parallel_tree_verify_accept_cubin import (
        ref_tree_kv_compact_commit_f32,
        ref_tree_spec_verify_accept_i32,
    )

    k_cache = torch.zeros((max_seq, h_kv, head_dim), dtype=torch.bfloat16)
    v_cache = torch.zeros((max_seq, h_kv, head_dim), dtype=torch.bfloat16)
    kv_pos = int(start_kv_pos)
    emitted: list[int] = []
    stopped = False
    stop_tok: int | None = None
    eos_t = torch.tensor(eos_ids, dtype=torch.int32)

    for r, spec in enumerate(rounds):
        acc = ref_tree_spec_verify_accept_i32(
            parent_idx=spec["parent_idx"].detach().cpu(),
            draft_tokens=spec["draft_tokens"].detach().cpu(),
            draft_probs=spec["draft_probs"].detach().cpu(),
            target_top1_ids=spec["target_top1_ids"].detach().cpu(),
            target_draft_probs=spec["target_draft_probs"].detach().cpu(),
            bonus_tokens=spec["bonus_tokens"].detach().cpu(),
            stop_tokens=eos_t,
            old_kv_len=kv_pos,
            max_depth=spec["max_depth"],
            rng_seed=rng_seed,
            rng_offset=r * rng_offset_stride,
            temperature=float(spec.get("temperature", 0.0)),
            greedy=spec.get("greedy"),
            sticky_stop=False,
        )
        n_acc = int(acc["accepted_len"][0].item())
        ref_tree_kv_compact_commit_f32(
            k_tree=spec["k_tree"].detach().cpu(),
            v_tree=spec["v_tree"].detach().cpu(),
            k_cache=k_cache,
            v_cache=v_cache,
            accepted_node_indices=acc["accepted_node_indices"],
            accepted_len=acc["accepted_len"],
            old_kv_len=kv_pos,
            kv_len_is_new=False,
            layout="thd",
        )
        toks = [int(acc["accepted_tokens"][i].item()) for i in range(n_acc)]
        emitted.extend(toks)
        kv_pos = int(acc["new_kv_len"][0].item())
        if int(acc["stop_hit"][0].item()) != 0:
            stopped = True
            stop_tok = toks[-1] if toks else None
            break

    return emitted, kv_pos, stopped, stop_tok, k_cache, v_cache


def test_cpu_device_state_layout_and_vram_footprint() -> None:
    """Verify required device tensors exist with exact shapes, contiguous views, and tiny footprint."""
    st = Burst8SpecDeviceState(burst_k=8, max_accept=6, b_tree=32, max_eos=16, device="cpu")
    assert tuple(st.d_token_ring.shape) == (9,)
    assert tuple(st.d_emitted_tokens.shape) == (48,)
    assert tuple(st.d_emitted_count.shape) == (1,)
    assert tuple(st.d_kv_pos.shape) == (1,)
    assert tuple(st.d_stop_hit.shape) == (1,)
    assert tuple(st.d_eos_ids.shape) == (16,)
    assert tuple(st.d_cur_token.shape) == (1,)
    assert tuple(st.d_draft_tokens.shape) == (32,)
    assert st.vram_bytes < 32768

    st.reset_sequence(initial_token=55, start_kv_pos=12, eos_ids=[151643, 151645])
    assert int(st.d_token_ring[0].item()) == 55
    assert int(st.d_cur_token[0].item()) == 55
    assert int(st.d_cur_token_i64[0].item()) == 55
    assert int(st.d_kv_pos[0].item()) == 12
    assert int(st.d_kv_pos_i64[0].item()) == 12
    assert int(st.d_draft_tokens[0].item()) == 55
    assert st.num_eos == 2


def test_cpu_b1_burst8_greedy_64tok_and_midburst_eos_parity() -> None:
    """CPU reference: 64-tok Burst-8 (`sync_reduction_x = 8.0x`) + EOS at steps 0, 3, 7, 27."""
    import torch

    eos_id = 250
    vocab = 256
    ctrl = BlackwellBurst8SpecLoopController(burst_k=8)

    # 1. Full 64-token Burst-8 decode (no EOS -> 8 bursts, 8 syncs -> exact 8.0x reduction)
    logits_64, expected_64 = _build_deterministic_b1_logits_table(
        torch, num_steps=64, vocab_size=vocab, eos_id=eos_id, eos_at_step=None, seed=4501
    )
    st = ctrl.create_state(burst_k=8, max_accept=1, device="cpu")
    st.reset_sequence(initial_token=9, start_kv_pos=32, eos_ids=[eos_id])
    step_ctr = {"i": 0}

    def _next_logits(_s: int, _state: Burst8SpecDeviceState) -> Any:
        row = logits_64[step_ctr["i"]].clone()
        step_ctr["i"] += 1
        return row

    res64 = ctrl.decode_b1_sequence(_next_logits, max_new_tokens=64, state=st, burst_k=8, backend="cpu")
    ref_toks, ref_kv, ref_stop, ref_stok = _run_single_step_cpu_b1_reference(
        logits_64, start_kv_pos=32, eos_ids={eos_id}
    )
    assert res64["tokens"] == ref_toks == expected_64
    assert res64["kv_pos"] == ref_kv == 96
    assert res64["stop_hit"] is ref_stop is False
    assert res64["host_syncs"] == 8
    assert res64["sync_reduction_x"] == 8.0

    # 2. Mid-burst EOS at steps 0, 3, 7 and multi-burst EOS at step 27
    for eos_step in (0, 3, 7, 27):
        n_total = 32 if eos_step >= 8 else 8
        logits_e, _ = _build_deterministic_b1_logits_table(
            torch, num_steps=n_total, vocab_size=vocab, eos_id=eos_id, eos_at_step=eos_step, seed=4510 + eos_step
        )
        st.reset_sequence(initial_token=11, start_kv_pos=20, eos_ids=[151643, eos_id, 248045])
        ctr = {"i": 0}

        def _next_e(_s: int, _state: Burst8SpecDeviceState) -> Any:
            idx = min(ctr["i"], n_total - 1)
            ctr["i"] += 1
            return logits_e[idx].clone()

        got = ctrl.decode_b1_sequence(_next_e, max_new_tokens=n_total, state=st, burst_k=8, backend="cpu")
        ref_t, ref_k, ref_s, ref_st = _run_single_step_cpu_b1_reference(
            logits_e, start_kv_pos=20, eos_ids={151643, eos_id, 248045}
        )
        assert got["tokens"] == ref_t, f"EOS@{eos_step}: token mismatch"
        assert len(got["tokens"]) == eos_step + 1
        assert got["tokens"][-1] == eos_id
        assert got["kv_pos"] == ref_k == 20 + eos_step + 1
        assert got["stop_hit"] is True and ref_s is True
        assert got["stop_token_id"] == ref_st == eos_id
        assert int(st.d_cur_token[0].item()) == eos_id


def test_cpu_b1_burst8_stochastic_topp_reppen_parity() -> None:
    """CPU reference: Stochastic top-k/top-p Philox + repetition penalty matches single-step bit-for-bit."""
    import torch

    vocab = 512
    eos_id = 500
    g = torch.Generator(device="cpu")
    g.manual_seed(9001)
    logits = torch.randn((24, vocab), generator=g, dtype=torch.float32)
    # Force EOS strongly at step 19 (mid-burst step 3 of Burst 2)
    logits[19, eos_id] = 40.0

    prompt = [3, 7, 11, 13, 19, 23]
    ctrl = BlackwellBurst8SpecLoopController(burst_k=8)
    st = ctrl.create_state(burst_k=8, max_accept=1, device="cpu")
    st.reset_sequence(initial_token=23, start_kv_pos=10, eos_ids=[eos_id], prompt_token_ids=prompt)

    idx_box = {"i": 0}

    def _fn(_s: int, _state: Burst8SpecDeviceState) -> Any:
        i = min(idx_box["i"], 23)
        idx_box["i"] += 1
        return logits[i].clone()

    got = ctrl.decode_b1_sequence(
        _fn,
        max_new_tokens=24,
        state=st,
        burst_k=8,
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        repetition_penalty=1.15,
        rng_seed=4545,
        rng_offset=7,
        backend="cpu",
    )
    ref_t, ref_k, ref_s, ref_st = _run_single_step_cpu_b1_reference(
        logits,
        start_kv_pos=10,
        eos_ids={eos_id},
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        repetition_penalty=1.15,
        rng_seed=4545,
        rng_offset=7,
        prompt_token_ids=prompt,
    )
    assert got["tokens"] == ref_t
    assert got["kv_pos"] == ref_k
    assert got["stop_hit"] is ref_s is True
    assert got["stop_token_id"] == ref_st == eos_id


def test_cpu_tree_verify_burst_0_partial_full_and_eos_kv_parity() -> None:
    """CPU: Zero-Sync Wave 44C Tree-Verify+Commit Burst (0/partial/full accept + EOS + exact KV cache!)."""
    import torch

    eos_id = 9999
    max_seq = 128
    h_kv = 2
    head_dim = 64
    ctrl = BlackwellBurst8SpecLoopController(burst_k=4, tree_rounds=4, max_accept=5)
    st = ctrl.create_state(burst_k=4, max_accept=5, b_tree=16, device="cpu")

    # Scenario 1: Greedy R=4 rounds with [0, 2, 4, 3] draft accepts -> 1+3+5+4 = 13 tokens in 1 host sync!
    # Scenario 2: Stochastic R=4 rounds with EOS at Round 1 pos 2 (draft accept -> EOS) -> Rounds 2 & 3 FROZEN!
    # Scenario 3: Greedy R=4 rounds with EOS at Round 0 pos 0 (immediate EOS!) -> Rounds 1..3 FROZEN!
    scenarios = [
        ("greedy_no_eos", False, [(0, None), (2, None), (4, None), (3, None)]),
        ("stoch_eos_r1", True, [(3, None), (2, 1), (4, None), (4, None)]),
        ("greedy_eos_r0", False, [(0, 0), (4, None), (4, None), (4, None)]),
    ]
    for name, stoch, plan in scenarios:
        rounds = [
            _build_spec_tree_round(
                torch,
                accept_drafts=acc_d,
                base_token=100 + r * 200,
                eos_id=eos_id,
                eos_at_pos=eos_pos,
                h_kv=h_kv,
                head_dim=head_dim,
                seed=500 + r,
                device="cpu",
                stochastic_mode=stoch,
            )
            for r, (acc_d, eos_pos) in enumerate(plan)
        ]
        k_cache = torch.zeros((max_seq, h_kv, head_dim), dtype=torch.bfloat16)
        v_cache = torch.zeros((max_seq, h_kv, head_dim), dtype=torch.bfloat16)
        st.reset_sequence(initial_token=77, start_kv_pos=16, eos_ids=[eos_id])

        def _prep(r: int, _state: Burst8SpecDeviceState) -> dict[str, Any]:
            return {**rounds[r], "k_cache": k_cache, "v_cache": v_cache}

        res = ctrl.run_tree_verify_burst(
            _prep,
            state=st,
            num_rounds=4,
            rng_seed=777,
            rng_offset_base=0,
            rng_offset_stride=64,
            backend="cpu",
        )
        ref_t, ref_kv, ref_stop, ref_st, k_ref, v_ref = _run_single_round_cpu_tree_reference(
            rounds,
            start_kv_pos=16,
            eos_ids=[eos_id],
            max_seq=max_seq,
            h_kv=h_kv,
            head_dim=head_dim,
            rng_seed=777,
            rng_offset_stride=64,
        )
        assert list(res.tokens) == ref_t, f"{name}: tokens mismatch"
        assert res.kv_pos == ref_kv, f"{name}: kv_pos mismatch"
        assert res.stop_hit is ref_stop, f"{name}: stop_hit mismatch"
        assert res.stop_token_id == ref_st, f"{name}: stop_token mismatch"
        assert res.host_syncs == 1
        assert torch.equal(k_cache, k_ref), f"{name}: K cache mismatch (possible post-EOS corruption!)"
        assert torch.equal(v_cache, v_ref), f"{name}: V cache mismatch (possible post-EOS corruption!)"
        assert int(st.d_cur_token[0].item()) == ref_t[-1]
        assert int(st.d_draft_tokens[0].item()) == ref_t[-1]

    tel = ctrl.telemetry()
    assert tel["verify_calls"] == 12
    assert tel["kv_commit_calls"] == 12


def test_between_request_auto_warmstart_coordinator_wave43b_and_wave44a() -> None:
    """Verify `maybe_trigger_between_request_warmstarts` activates real Wave 43B & Wave 44A at exact thresholds."""
    import torch
    from qwen_learning.blackwell_eagle_spectral_warmstart import (
        BlackwellEagleSpectralWarmstarter,
        HoldoutGateConfig,
        RidgeSolverConfig,
    )
    from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
        ParallelDistillationConfig,
        ParallelEagleV2Distiller,
        ParallelHorizonConfig,
        ParallelHorizonHead,
        ParallelMedusaEagleV2Drafter,
    )
    from qwen_learning.blackwell_preconditioned_lmhead_bnb_cubin import (
        OnlineActivationRMSTracker,
    )

    # Tiny real EAGLE-V2 + LM Head on CPU (fast < 1 s test, zero mock math!)
    d_h = 32
    vocab = 64
    num_h = 2
    g = torch.Generator(device="cpu")
    g.manual_seed(4545)
    tok_embed = torch.nn.Embedding(vocab, d_h)
    lm_head = torch.nn.Linear(d_h, vocab, bias=False)
    with torch.no_grad():
        tok_embed.weight.copy_(torch.randn((vocab, d_h), generator=g) * 0.2)
        lm_head.weight.copy_(torch.randn((vocab, d_h), generator=g) * 0.5)
    fn_w = torch.ones((d_h,), dtype=torch.float32)

    head_cfg = ParallelHorizonConfig(
        hidden_size=d_h,
        num_horizons=num_h,
        fuse_rank=16,
        mixer_dim=16,
        num_heads=4,
        ffn_dim=24,
        horizon_rank=8,
    )
    head = ParallelHorizonHead(head_cfg, device="cpu")
    drafter = ParallelMedusaEagleV2Drafter(head)
    dist_cfg = ParallelDistillationConfig(
        ring_capacity=256,
        val_capacity=64,
        topk=4,
    )
    distiller = ParallelEagleV2Distiller(
        drafter,
        tok_embed=tok_embed,
        lm_head=lm_head,
        final_norm_weight=fn_w,
        config=dist_cfg,
    )
    ws = BlackwellEagleSpectralWarmstarter(
        solver_config=RidgeSolverConfig(low_rank=12, min_samples=32),
        gate_config=HoldoutGateConfig(min_val_samples=8),
        device="cpu",
    )
    rms_tracker = OnlineActivationRMSTracker(hidden_size=d_h)

    # Duck-typed runtime mirroring exact Qwen4E8NativeRuntime attributes!
    rt = SimpleNamespace(
        device=torch.device("cpu"),
        model=SimpleNamespace(lm_head=lm_head),
        _hardware_profile={"arch": "sm_120a"},
        _eagle_v2_distiller=distiller,
        _eagle_v2_horizon_booster=None,
        _eagle_spectral_warmstart_enabled=True,
        _eagle_spectral_warmstart_init_failed=False,
        _eagle_spectral_warmstart_done=False,
        _eagle_spectral_last_solve_n=0,
        _eagle_spectral_milestones=(64, 128, 256),
        _eagle_spectral_warmstarter=ws,
        _eagle_v2_live_eval_steps=50,
        _eagle_v2_live_alpha_ema=1.0,
        _eagle_v2_live_accept_ema=0.0,
        _precond_lmhead_bnb_enabled=True,
        _precond_lmhead_init_failed=False,
        _precond_lmhead_engine=None,
        _precond_lmhead_rms_tracker=rms_tracker,
        _precond_lmhead_head=None,
        _precond_lmhead_attach_info={"index_built": False},
    )

    # Structured linear transition law so spectral ridge genuinely achieves high holdout accuracy!
    w_true = torch.randn((d_h, d_h), generator=g) * 0.25
    seq_ctr = {"sid": 0}

    def _add_transitions(count: int) -> None:
        seq_ctr["sid"] += 1
        sid = seq_ctr["sid"]
        h_cur = torch.randn((d_h,), generator=g)
        for step in range(count):
            tok_id = int(torch.argmax(lm_head(h_cur)).item())
            e_cur = tok_embed.weight[tok_id]
            h_next = h_cur + 0.35 * (h_cur @ w_true) + 0.20 * e_cur
            l_next = lm_head(h_next)
            distiller.record_transition(
                h_cur,
                tok_id,
                h_next,
                l_next,
                sequence_id=sid,
                step_idx=step,
            )
            h_cur = h_next

    # 1. Below thresholds (30 train transitions < 64, 8 RMS samples < 16) -> NEITHER triggers!
    _add_transitions(35)
    for _ in range(8):
        rms_tracker.update(torch.randn((1, d_h), generator=g) * 3.0)
    assert len(distiller.train_buffer) < 64
    assert rms_tracker.sample_count == 8

    rep0 = maybe_trigger_between_request_warmstarts(
        rt,
        min_eagle_samples=64,
        min_rms_samples=16,
        precond_num_clusters=8,
        precond_global_rank=4,
        precond_cluster_rank=2,
    )
    assert rep0["any_triggered"] is False
    assert rep0["eagle_spectral_warmstart"]["triggered"] is False
    assert rep0["precond_lmhead_bnb"]["triggered"] is False
    assert ws.solves_count == 0
    assert rt._precond_lmhead_head is None

    # 2. Cross BOTH thresholds (>= 64 train transitions AND >= 16 RMS samples) -> BOTH trigger!
    while len(distiller.train_buffer) < 72:
        _add_transitions(20)
    for _ in range(12):
        rms_tracker.update(torch.randn((1, d_h), generator=g) * 3.0)
    assert len(distiller.train_buffer) >= 64
    assert rms_tracker.sample_count >= 16

    rep1 = maybe_trigger_between_request_warmstarts(
        rt,
        min_eagle_samples=64,
        min_rms_samples=16,
        precond_num_clusters=8,
        precond_global_rank=4,
        precond_cluster_rank=2,
    )
    assert rep1["any_triggered"] is True
    assert rep1["eagle_spectral_warmstart"]["triggered"] is True
    assert rep1["eagle_spectral_warmstart"]["solves_count_after"] >= 1
    assert ws.solves_count >= 1
    assert rt._eagle_spectral_last_solve_n >= 64

    assert rep1["precond_lmhead_bnb"]["triggered"] is True
    assert rep1["precond_lmhead_bnb"]["built"] is True
    assert rt._precond_lmhead_head is not None
    assert rt._precond_lmhead_attach_info["index_built"] is True

    # Verify 0.000% IQ loss on the auto-built Wave 44A head!
    h_q = torch.randn((8, d_h), generator=g)
    exact_check = rt._precond_lmhead_head.verify_exactness(h_q, k_values=(1, 4))
    assert exact_check["exact_argmax_verified"] is True

    # 3. Calling again immediately -> idempotent (no duplicate solve/build!)
    rep2 = maybe_trigger_between_request_warmstarts(
        rt,
        min_eagle_samples=64,
        min_rms_samples=16,
        precond_num_clusters=8,
        precond_global_rank=4,
        precond_cluster_rank=2,
    )
    assert rep2["any_triggered"] is False
    assert rep2["eagle_spectral_warmstart"]["triggered"] is False
    assert rep2["precond_lmhead_bnb"]["already_built"] is True
    assert rep2["precond_lmhead_bnb"]["triggered"] is False
    # Strictly JSON-serializable with allow_nan=False
    json.dumps(rep1, allow_nan=False)
    json.dumps(rep2, allow_nan=False)


def test_attach_detach_qwen4_runtime_and_json_telemetry() -> None:
    """Verify `attach_to_qwen4_runtime`, counter propagation, JSON telemetry, and clean detach."""
    import torch

    rt = SimpleNamespace(
        device=torch.device("cpu"),
        _hardware_profile={"arch": "sm_120a"},
        _gpu_sampler_burst_tokens=0,
        _gpu_sampler_host_syncs=0,
        _tree_verify_commit_calls=0,
        _tree_kv_commit_calls=0,
        _gpu_ple_gather_can_burst8=True,
    )
    ctrl = BlackwellBurst8SpecLoopController(burst_k=8, tree_rounds=2, max_accept=5)
    info = attach_to_qwen4_runtime(rt, controller=ctrl, burst_k=8, tree_rounds=2, max_accept=5)
    assert info["attached"] is True
    assert info["burst8_ple_unlocked"] is True
    assert rt._burst8_spec_controller is ctrl
    assert callable(rt.burst8_spec_controller_telemetry)
    assert callable(rt.maybe_trigger_between_request_warmstarts)

    # Run 1 Burst-8 B=1 flush -> runtime sync_reduction_x becomes 8.0x!
    logits_8, _ = _build_deterministic_b1_logits_table(
        torch, num_steps=8, vocab_size=128, eos_id=127, eos_at_step=None, seed=88
    )
    ctrl.state.reset_sequence(initial_token=5, start_kv_pos=0, eos_ids=[127])
    res_b1 = ctrl.run_b1_burst(lambda s, _st: logits_8[s].clone(), burst_k=8, backend="cpu")
    assert res_b1.emitted_count == 8
    assert rt._gpu_sampler_burst_tokens == 8
    assert rt._gpu_sampler_host_syncs == 1

    # Run 1 Tree-Verify burst (R=2) with KV commit -> runtime Wave 44C counters become 2 / 2!
    r0 = _build_spec_tree_round(torch, accept_drafts=2, base_token=10, eos_id=127, h_kv=2, head_dim=32)
    r1 = _build_spec_tree_round(torch, accept_drafts=3, base_token=50, eos_id=127, h_kv=2, head_dim=32)
    k_c = torch.zeros((64, 2, 32), dtype=torch.bfloat16)
    v_c = torch.zeros((64, 2, 32), dtype=torch.bfloat16)
    ctrl.state.reset_sequence(initial_token=5, start_kv_pos=0, eos_ids=[127])
    res_tr = ctrl.run_tree_verify_burst(
        lambda r, _st: {**(r0 if r == 0 else r1), "k_cache": k_c, "v_cache": v_c},
        num_rounds=2,
        backend="cpu",
    )
    assert res_tr.emitted_count == 7  # (2+1) + (3+1)
    assert rt._tree_verify_commit_calls == 2
    assert rt._tree_kv_commit_calls == 2

    tel = rt.burst8_spec_controller_telemetry()
    encoded = json.dumps(tel, allow_nan=False)
    assert "sync_reduction_x" in encoded
    assert tel["b1_sync_reduction_x"] == 8.0
    assert tel["verify_calls"] == 2
    assert tel["kv_commit_calls"] == 2

    ctrl.detach_from_qwen4_runtime(rt)
    assert not hasattr(rt, "_burst8_spec_controller")
    assert not hasattr(rt, "burst8_spec_controller_telemetry")


# =============================================================================
# Section 3: Live RTX 5090 CUDA Proofs (< 512 MiB VRAM!)
# =============================================================================
@pytest.mark.skipif(not _has_cuda(), reason="Live CUDA GPU required")
def test_cuda_b1_burst8_greedy_and_stochastic_exact_parity_and_eos_positions() -> None:
    """Live RTX 5090: 100.0% bit-exact parity for 64-tok Burst-8 + mid-burst EOS (0, 3, 7, 27) & stochastic!"""
    import torch

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    torch.cuda.reset_peak_memory_stats(dev)

    ctrl = BlackwellBurst8SpecLoopController(burst_k=8, strict_zero_spill=True)
    ctrl.warmup(device=dev, warmup_sampler=True, warmup_tree_verify=False)
    st = ctrl.create_state(burst_k=8, max_accept=1, b_tree=16, device=dev)

    vocab = 4096
    eos_id = 4090

    # 1. 64-token Greedy BF16 Burst-8 -> exact parity + sync_reduction_x == 8.0x
    logits_64, expected_64 = _build_deterministic_b1_logits_table(
        torch, num_steps=64, vocab_size=vocab, eos_id=eos_id, eos_at_step=None, seed=7001, dtype=torch.bfloat16, device=dev
    )
    st.reset_sequence(initial_token=12, start_kv_pos=64, eos_ids=[eos_id])
    ctr = {"i": 0}

    def _next64(_s: int, _state: Burst8SpecDeviceState) -> Any:
        row = logits_64[ctr["i"]].clone()
        ctr["i"] += 1
        return row

    got64 = ctrl.decode_b1_sequence(_next64, max_new_tokens=64, state=st, burst_k=8, backend="cuda")
    ref64, ref_kv64, ref_stop64, _ = _run_single_step_cpu_b1_reference(
        logits_64, start_kv_pos=64, eos_ids={eos_id}
    )
    assert got64["tokens"] == ref64 == expected_64
    assert got64["kv_pos"] == ref_kv64 == 128
    assert got64["stop_hit"] is ref_stop64 is False
    assert got64["host_syncs"] == 8
    assert got64["sync_reduction_x"] >= 7.5
    assert got64["sync_reduction_x"] == 8.0

    # 2. Mid-burst EOS at steps 0, 3, 7 and multi-burst EOS at token 27 (FP32)
    for eos_step in (0, 3, 7, 27):
        n_tot = 32 if eos_step >= 8 else 8
        logits_e, _ = _build_deterministic_b1_logits_table(
            torch, num_steps=n_tot, vocab_size=vocab, eos_id=eos_id, eos_at_step=eos_step, seed=7100 + eos_step, dtype=torch.float32, device=dev
        )
        st.reset_sequence(initial_token=5, start_kv_pos=40, eos_ids=[151643, eos_id, 248045])
        c_e = {"i": 0}

        def _next_e(_s: int, _state: Burst8SpecDeviceState) -> Any:
            idx = min(c_e["i"], n_tot - 1)
            c_e["i"] += 1
            return logits_e[idx].clone()

        got = ctrl.decode_b1_sequence(_next_e, max_new_tokens=n_tot, state=st, burst_k=8, backend="cuda")
        ref_t, ref_kv, ref_s, ref_st = _run_single_step_cpu_b1_reference(
            logits_e, start_kv_pos=40, eos_ids={151643, eos_id, 248045}
        )
        assert got["tokens"] == ref_t, f"CUDA B=1 EOS@{eos_step} token mismatch"
        assert len(got["tokens"]) == eos_step + 1
        assert got["kv_pos"] == ref_kv == 40 + eos_step + 1
        assert got["stop_hit"] is True and ref_s is True
        assert got["stop_token_id"] == ref_st == eos_id

    # 3. Stochastic top-k/top-p Philox + repetition penalty (live CUDA `.cubin` vs CPU reference)
    g = torch.Generator(device="cpu")
    g.manual_seed(7200)
    logits_st = torch.randn((24, 1024), generator=g, dtype=torch.float32).to(dev)
    logits_st[19, 999] = 40.0
    prompt = [4, 8, 15, 16, 23, 42]
    st.reset_sequence(initial_token=42, start_kv_pos=16, eos_ids=[999], prompt_token_ids=prompt)
    c_st = {"i": 0}

    def _next_st(_s: int, _state: Burst8SpecDeviceState) -> Any:
        idx = min(c_st["i"], 23)
        c_st["i"] += 1
        return logits_st[idx].clone()

    got_st = ctrl.decode_b1_sequence(
        _next_st,
        max_new_tokens=24,
        state=st,
        burst_k=8,
        temperature=0.75,
        top_k=32,
        top_p=0.92,
        repetition_penalty=1.15,
        rng_seed=8080,
        rng_offset=3,
        backend="cuda",
    )
    ref_t, ref_kv, ref_s, ref_st = _run_single_step_cpu_b1_reference(
        logits_st,
        start_kv_pos=16,
        eos_ids={999},
        temperature=0.75,
        top_k=32,
        top_p=0.92,
        repetition_penalty=1.15,
        rng_seed=8080,
        rng_offset=3,
        prompt_token_ids=prompt,
    )
    assert got_st["tokens"] == ref_t
    assert got_st["kv_pos"] == ref_kv
    assert got_st["stop_hit"] is ref_s is True
    assert got_st["stop_token_id"] == ref_st == 999

    peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    assert peak_mib < 512.0, f"Peak VRAM {peak_mib:.1f} MiB exceeded 512 MiB safety gate!"


@pytest.mark.skipif(not _has_cuda(), reason="Live CUDA GPU required")
def test_cuda_tree_verify_commit_burst_exact_parity_0_partial_full_and_eos() -> None:
    """Live RTX 5090: Wave 44C Tree-Verify + KV-Commit Burst (`R=4`, 0/partial/full accept + EOS + exact KV!)."""
    import torch

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    torch.cuda.reset_peak_memory_stats(dev)

    ctrl = BlackwellBurst8SpecLoopController(burst_k=4, tree_rounds=4, max_accept=5, strict_zero_spill=True)
    ctrl.warmup(device=dev, warmup_sampler=False, warmup_tree_verify=True)
    st = ctrl.create_state(burst_k=4, max_accept=5, b_tree=16, device=dev)

    eos_id = 248045
    max_seq = 128
    h_kv = 2
    head_dim = 128

    scenarios = [
        # Full 4-round greedy burst: 0 + 2 + 4 + 4 drafts accepted -> 1 + 3 + 5 + 5 = 14 tokens / 1 sync!
        ("cuda_greedy_mixed", False, [(0, None), (2, None), (4, None), (4, None)]),
        # Full 4-round greedy burst: all full accepts -> 5 * 4 = 20 tokens / 1 sync!
        ("cuda_greedy_full20", False, [(4, None), (4, None), (4, None), (4, None)]),
        # Stochastic Leviathan/Chen burst hitting EOS at Round 1 draft pos 2 -> Rounds 2 & 3 FROZEN (0 KV leak!)
        ("cuda_stoch_eos_r1", True, [(3, None), (2, 2), (4, None), (4, None)]),
        # Greedy burst hitting EOS immediately at Round 0 pos 0 -> Rounds 1, 2, 3 FROZEN!
        ("cuda_greedy_eos_r0", False, [(0, 0), (4, None), (4, None), (4, None)]),
        # Greedy burst hitting EOS on final Round 3 pos 1 -> exact truncation!
        ("cuda_greedy_eos_r3", False, [(2, None), (1, None), (3, None), (3, 1)]),
    ]

    for name, stoch, plan in scenarios:
        rounds = [
            _build_spec_tree_round(
                torch,
                accept_drafts=acc_d,
                base_token=200 + r * 300,
                eos_id=eos_id,
                eos_at_pos=eos_pos,
                h_kv=h_kv,
                head_dim=head_dim,
                seed=800 + r,
                device=dev,
                stochastic_mode=stoch,
            )
            for r, (acc_d, eos_pos) in enumerate(plan)
        ]
        k_cache = torch.zeros((max_seq, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
        v_cache = torch.zeros((max_seq, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
        st.reset_sequence(initial_token=99, start_kv_pos=24, eos_ids=[151643, eos_id])

        def _prep(r: int, _state: Burst8SpecDeviceState) -> dict[str, Any]:
            return {**rounds[r], "k_cache": k_cache, "v_cache": v_cache}

        res = ctrl.run_tree_verify_burst(
            _prep,
            state=st,
            num_rounds=4,
            rng_seed=9191,
            rng_offset_base=0,
            rng_offset_stride=64,
            backend="cuda",
        )
        ref_t, ref_kv, ref_stop, ref_st, k_ref, v_ref = _run_single_round_cpu_tree_reference(
            rounds,
            start_kv_pos=24,
            eos_ids=[151643, eos_id],
            max_seq=max_seq,
            h_kv=h_kv,
            head_dim=head_dim,
            rng_seed=9191,
            rng_offset_stride=64,
        )
        assert list(res.tokens) == ref_t, f"{name}: token sequence mismatch"
        assert res.kv_pos == ref_kv, f"{name}: kv_pos mismatch"
        assert res.stop_hit is ref_stop, f"{name}: stop_hit mismatch"
        assert res.stop_token_id == ref_st, f"{name}: stop_token mismatch"
        assert res.host_syncs == 1
        assert torch.equal(k_cache.cpu(), k_ref), f"{name}: GPU K cache diverged from CPU ref!"
        assert torch.equal(v_cache.cpu(), v_ref), f"{name}: GPU V cache diverged from CPU ref!"
        assert int(st.d_cur_token[0].item()) == ref_t[-1]
        assert int(st.d_draft_tokens[0].item()) == ref_t[-1]

    tel = ctrl.telemetry()
    assert tel["verify_calls"] == 20
    assert tel["kv_commit_calls"] == 20
    assert tel["tree_sync_reduction_x"] > 5.0
    peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    assert peak_mib < 512.0


@pytest.mark.skipif(not _has_cuda(), reason="Live CUDA GPU required")
def test_cuda_cudagraph_32step_replay_invariance_mutation_and_poisoning() -> None:
    """Live RTX 5090: 32-step CUDAGraph replay invariance with input mutation + output poisoning (B=1 & Tree)."""
    import torch

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    torch.cuda.reset_peak_memory_stats(dev)

    # -------------------------------------------------------------------------
    # Part A: B=1 Burst-8 CUDAGraph 32-Step Replay (4x8) with Mutation & Poisoning
    # -------------------------------------------------------------------------
    vocab = 2048
    eos_id = 2040
    ctrl_b1 = BlackwellBurst8SpecLoopController(burst_k=8, strict_zero_spill=True)
    ctrl_b1.warmup(device=dev, warmup_sampler=True, warmup_tree_verify=False)
    st_b1 = ctrl_b1.create_state(burst_k=8, max_accept=1, device=dev)

    # Static GPU-resident lookup table indexed by `d_kv_pos` (`table[kv_pos]` -> logits `[vocab]`)
    logits_table = torch.empty((64, vocab), dtype=torch.bfloat16, device=dev)
    logits_step_buf = torch.empty((vocab,), dtype=torch.bfloat16, device=dev)

    def _b1_step() -> None:
        torch.index_select(logits_table, 0, st_b1.d_kv_pos, out=logits_step_buf.unsqueeze(0))
        ctrl_b1.step_b1_decode_zero_sync(
            logits_step_buf,
            state=st_b1,
            step_idx=AUTO_STEP_SENTINEL,
            burst_k=8,
            temperature=0.0,
            repetition_penalty=1.0,
            update_recent=False,
            include_eos=True,
            reset_burst_on_step0=True,
            reset_stop_on_step0=False,
            backend="cuda",
        )

    # Warmup & capture 1-step B=1 CUDAGraph
    t0_data, _ = _build_deterministic_b1_logits_table(
        torch, num_steps=64, vocab_size=vocab, eos_id=eos_id, seed=9100, dtype=torch.bfloat16, device=dev
    )
    logits_table.copy_(t0_data)
    st_b1.reset_sequence(initial_token=3, start_kv_pos=0, eos_ids=[eos_id])

    cap_stream = torch.cuda.Stream(device=dev)
    torch.cuda.synchronize(dev)
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            _b1_step()
    torch.cuda.synchronize(dev)

    st_b1.reset_sequence(initial_token=3, start_kv_pos=0, eos_ids=[eos_id])
    torch.cuda.synchronize(dev)
    g_b1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_b1, stream=cap_stream):
        _b1_step()
    torch.cuda.synchronize(dev)

    # Run TWO completely different mutated 32-step sequences (4 x Burst-8 = 32 steps each!)
    # poisoning ALL output buffers before every sequence and every burst!
    for trial, seed_val, eos_pos in ((0, 9201, None), (1, 9202, 27)):
        new_table, _ = _build_deterministic_b1_logits_table(
            torch, num_steps=64, vocab_size=vocab, eos_id=eos_id, eos_at_step=eos_pos, seed=seed_val, dtype=torch.bfloat16, device=dev
        )
        # In-place input mutation + aggressive output poisoning!
        logits_table.copy_(new_table)
        st_b1.reset_sequence(initial_token=7 + trial, start_kv_pos=0, eos_ids=[eos_id])
        st_b1.d_emitted_tokens.fill_(-77777)
        st_b1.d_token_ring[1:].fill_(-88888)
        st_b1.d_sampled_tok.fill_(-99999)

        got_toks: list[int] = []
        final_kv = 0
        hit_stop = False
        for _burst in range(4):  # 4 * 8 = 32 steps
            st_b1.d_emitted_tokens.fill_(-55555)
            res = ctrl_b1.run_b1_cudagraph_burst(g_b1.replay, state=st_b1, burst_k=8)
            got_toks.extend(res.tokens)
            final_kv = res.kv_pos
            if res.stop_hit:
                hit_stop = True
                break

        ref_t, ref_kv, ref_s, _ = _run_single_step_cpu_b1_reference(
            new_table[:32], start_kv_pos=0, eos_ids={eos_id}
        )
        assert got_toks == ref_t, f"B=1 CUDAGraph trial {trial} mismatch"
        assert final_kv == ref_kv
        assert hit_stop is ref_s

    # -------------------------------------------------------------------------
    # Part B: Tree-Verify + KV-Commit CUDAGraph 32-Round Replay with Mutation & Poisoning
    # -------------------------------------------------------------------------
    ctrl_tr = BlackwellBurst8SpecLoopController(burst_k=4, tree_rounds=4, max_accept=5, strict_zero_spill=True)
    ctrl_tr.warmup(device=dev, warmup_sampler=False, warmup_tree_verify=True)
    st_tr = ctrl_tr.create_state(burst_k=4, max_accept=5, b_tree=16, device=dev)

    max_seq = 256
    h_kv = 2
    head_dim = 64
    k_cache = torch.zeros((max_seq, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
    v_cache = torch.zeros((max_seq, h_kv, head_dim), dtype=torch.bfloat16, device=dev)

    # Fixed-address tree inputs mutated in-place between replays!
    seed_spec = _build_spec_tree_round(
        torch, accept_drafts=2, base_token=100, eos_id=eos_id, h_kv=h_kv, head_dim=head_dim, seed=9300, device=dev
    )
    d_par = seed_spec["parent_idx"].clone()
    d_dtok = seed_spec["draft_tokens"].clone()
    d_top1 = seed_spec["target_top1_ids"].clone()
    d_kt = seed_spec["k_tree"].clone()
    d_vt = seed_spec["v_tree"].clone()

    def _tree_round_step() -> None:
        ctrl_tr.step_tree_verify_commit_zero_sync(
            parent_idx=d_par,
            draft_tokens=d_dtok,
            state=st_tr,
            target_top1_ids=d_top1,
            k_tree=d_kt,
            v_tree=d_vt,
            k_cache=k_cache,
            v_cache=v_cache,
            max_depth=4,
            temperature=0.0,
            greedy=True,
            step_idx=AUTO_STEP_SENTINEL,
            num_rounds=4,
            reset_burst_on_step0=True,
            backend="cuda",
        )

    st_tr.reset_sequence(initial_token=1, start_kv_pos=0, eos_ids=[eos_id])
    torch.cuda.synchronize(dev)
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            _tree_round_step()
    torch.cuda.synchronize(dev)

    st_tr.reset_sequence(initial_token=1, start_kv_pos=0, eos_ids=[eos_id])
    k_cache.zero_()
    v_cache.zero_()
    torch.cuda.synchronize(dev)
    g_tr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_tr, stream=cap_stream):
        _tree_round_step()
    torch.cuda.synchronize(dev)

    # Replay 32 tree rounds (8 bursts of 4 rounds), mutating inputs & poisoning outputs!
    st_tr.reset_sequence(initial_token=1, start_kv_pos=0, eos_ids=[eos_id])
    k_cache.zero_()
    v_cache.zero_()
    all_specs: list[dict[str, Any]] = []
    got_tree_toks: list[int] = []
    final_tree_kv = 0

    for burst_idx in range(8):
        # Poison emitted buffer before each 4-round burst
        st_tr.d_emitted_tokens.fill_(-66666)
        st_tr.d_round_acc_tokens.fill_(-44444)
        for r in range(4):
            g_idx = burst_idx * 4 + r
            acc_d = g_idx % 5  # Cycles 0, 1, 2, 3, 4 drafts accepted!
            spec = _build_spec_tree_round(
                torch,
                accept_drafts=acc_d,
                base_token=50 + g_idx * 30,
                eos_id=eos_id,
                h_kv=h_kv,
                head_dim=head_dim,
                seed=9400 + g_idx,
                device=dev,
            )
            all_specs.append(spec)
            d_par.copy_(spec["parent_idx"])
            d_dtok.copy_(spec["draft_tokens"])
            d_top1.copy_(spec["target_top1_ids"])
            d_kt.copy_(spec["k_tree"])
            d_vt.copy_(spec["v_tree"])
            g_tr.replay()
        res_tr = ctrl_tr.flush_burst(state=st_tr, mode="tree_verify_burst", burst_steps=4, tree_rounds=4)
        got_tree_toks.extend(res_tr.tokens)
        final_tree_kv = res_tr.kv_pos

    ref_t, ref_kv, _, _, k_ref, v_ref = _run_single_round_cpu_tree_reference(
        all_specs,
        start_kv_pos=0,
        eos_ids=[eos_id],
        max_seq=max_seq,
        h_kv=h_kv,
        head_dim=head_dim,
    )
    assert got_tree_toks == ref_t
    assert final_tree_kv == ref_kv
    assert torch.equal(k_cache.cpu(), k_ref)
    assert torch.equal(v_cache.cpu(), v_ref)

    peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    assert peak_mib < 512.0


@pytest.mark.skipif(not _has_cuda(), reason="Live CUDA GPU required")
def test_cuda_wddm_64tok_burst8_vs_burst1_speedup_and_vram_gate() -> None:
    """Live RTX 5090: Prove `sync_reduction_x >= 7.5x` (`8.0x`), WDDM speedup > 1.0x, & `< 512 MiB` VRAM."""
    import torch

    ctrl = BlackwellBurst8SpecLoopController(burst_k=8, strict_zero_spill=True)
    report = ctrl.benchmark_burst8_vs_burst1_wddm(
        num_tokens=64,
        vocab_size=32768,
        hidden_size=256,
        burst_k=8,
        warmup_runs=3,
        bench_runs=15,
        device="cuda:0",
    )
    assert report["parity_ok"] is True
    assert report["burst1_host_syncs"] == 64
    assert report["burstk_host_syncs"] == 8
    assert report["sync_reduction_x"] >= 7.5
    assert report["sync_reduction_x"] == 8.0
    assert report["wddm_speedup_median_x"] > 1.0
    assert report["peak_vram_mib"] < 512.0

    # Also measure standalone `hlx_burst8_decode_control_step_i32` microsecond latency via CUDAGraph
    dev = torch.device("cuda", 0)
    st = ctrl.create_state(burst_k=8, max_accept=1, device=dev)
    st.reset_sequence(initial_token=1, start_kv_pos=0, eos_ids=[99999])
    st.d_sampled_tok.fill_(7)
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=dev)
    torch.cuda.synchronize(dev)
    with torch.cuda.stream(s):
        ctrl.launch_control_step(st.d_sampled_tok, state=st, burst_k=8, backend="cuda")
    torch.cuda.synchronize(dev)
    with torch.cuda.graph(g, stream=s):
        for _ in range(64):
            ctrl.launch_control_step(st.d_sampled_tok, state=st, burst_k=8, backend="cuda")
    torch.cuda.synchronize(dev)
    g.replay()
    torch.cuda.synchronize(dev)

    lat_samples: list[float] = []
    for _ in range(12):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g.replay()
        ev1.record()
        torch.cuda.synchronize(dev)
        lat_samples.append((float(ev0.elapsed_time(ev1)) * 1000.0) / 64.0)
    lat_samples.sort()
    assert lat_samples[0] < 10.0, f"Control kernel latency unexpectedly high: {lat_samples[0]:.3f} us"


if __name__ == "__main__":
    passed = 0
    skipped = 0
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if getattr(_fn, "_skip_cond", False):
                print(f"SKIP {_name} ({getattr(_fn, '_skip_reason', '')})")
                skipped += 1
                continue
            _fn()
            print(f"PASS {_name}")
            passed += 1
    print(f"ALL DONE: {passed} passed, {skipped} skipped")

