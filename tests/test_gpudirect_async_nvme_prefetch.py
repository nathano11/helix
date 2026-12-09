"""Rigorous CPU-verified pytest suite for Wave 17C: Zero-Copy Direct-I/O & GPUDirect Storage
(`cuFile` / Async Double-Buffered Prefetcher) for 10B-Token Cold KV & Kimi 896-Expert Cold Banks.

Covers all Wave 17C deliverables on CPU (`CUDA_VISIBLE_DEVICES=""`) using `tmp_path`:
  1. Lazy `torch` import verification (pure-Python CRC32C/SHA-256, `DirectNVMePageStore` disk I/O,
     capability detection, and PCIe Gen4/Gen5 Kimi-896 & 10B-KV projections NEVER import `torch`).
  2. RFC 3720 Castagnoli CRC32C exact test vectors + SHA-256 + 4 KiB alignment helpers.
  3. Real disk-backed 4 KiB-aligned `DirectNVMePageStore` byte-exact read/write across transports
     (`auto`, `overlapped_threadpool`, `mmap`, and fail-closed `cufile` rejection when unavailable)
     and verification modes (`crc32c`, `sha256`, `both`), including concurrent `read_pages_batch_into`.
  4. Strictly 2-slot `PingPongBufferRing` pointer invariance (`steady_state_reallocations == 0`)
     and `LayerLookaheadPredictor` at Kimi-896 expert fan-out + 10B cold KV scale.
  5. `AsyncNVMeVRAMPrefetcher` real wall-clock async overlap vs synchronous blocking reads
     (`>= 85%` NVMe I/O latency hidden, `0.0` max abs diff, `2` slots, `0` reallocations) +
     fail-closed misprediction fallback reconciliation (`0.0` parity even on imperfect lookahead!).
  6. Exact PCIe Gen4/Gen5 hardware streaming latency projections for `Kimi-K3.1-Pro (896 experts/layer)`
     and `10B-Token Cold KV` (`< 0.5 ms` exposed cold-page stall!).
  7. Exhaustive fail-closed negative controls: corrupted payload/header byte (CRC32C & SHA-256),
     bank-kind mismatch, unaligned offset/size, missing page ID, out-of-bounds read/write,
     plus strict LF (`zero \\r`) and zero unregistered `HELIX_*` token checks.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.gpudirect_async_nvme_prefetch import (
    BANK_COLD_KV,
    BANK_GENERIC,
    BANK_MOE_EXPERT,
    PAGE_ALIGNMENT_BYTES,
    PAGE_HEADER_BYTES,
    AlignmentError,
    AsyncNVMeVRAMPrefetcher,
    DirectNVMePageStore,
    GPUDirectUnavailableError,
    LayerLookaheadPredictor,
    LayerPrefetchPlan,
    NVMeIntegrityError,
    PageChecksumError,
    PageNotFoundError,
    PageOutOfBoundsError,
    PingPongBufferRing,
    align_up_4k,
    benchmark_gpudirect_nvme_prefetch,
    crc32c,
    detect_gpudirect_capabilities,
    is_4k_aligned,
    project_10b_kv_nvme_streaming_latency,
    project_combined_kimi896_and_10b_kv_streaming,
    project_kimi896_nvme_streaming_latency,
    sha256_digest,
)


def test_lazy_torch_import_and_pure_python_disk_store(tmp_path: Path) -> None:
    """Importing gpudirect_async_nvme_prefetch & using DirectNVMePageStore/projections must NOT import torch."""
    repo_root = Path(__file__).resolve().parents[1]
    store_file = tmp_path / "lazy_nvme_check.bin"
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "import qwen_learning.gpudirect_async_nvme_prefetch as m\n"
        "assert 'torch' not in sys.modules, 'torch was imported eagerly on module import'\n"
        "assert m.crc32c(b'123456789') == 0xE3069283\n"
        "caps = m.detect_gpudirect_capabilities(probe_cuda=False)\n"
        "assert caps.selected_transport in ('cufile', 'pread', 'overlapped_threadpool')\n"
        f"with m.DirectNVMePageStore(Path({str(store_file)!r}), page_slot_bytes=8192, verify_mode='both') as st:\n"
        "    rec = st.write_page(0, b'wave17c-zero-torch-payload', bank_kind=m.BANK_COLD_KV)\n"
        "    assert rec.file_offset == 0 and rec.slot_bytes == 8192\n"
        "    assert st.read_page(0, expected_bank_kind=m.BANK_COLD_KV) == b'wave17c-zero-torch-payload'\n"
        "proj = m.project_combined_kimi896_and_10b_kv_streaming()\n"
        "assert proj['kimi_896_experts']['all_profiles_under_stall_gate']\n"
        "assert proj['ten_billion_cold_kv']['all_profiles_under_stall_gate']\n"
        "assert proj['combined_same_layer']['all_profiles_under_stall_gate']\n"
        "assert 'torch' not in sys.modules, 'pure-Python APIs unexpectedly imported torch'\n"
        "print('LAZY_W17C_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_W17C_OK" in proc.stdout


def test_crc32c_rfc3720_vectors_and_4k_alignment_helpers() -> None:
    """Castagnoli CRC32C matches RFC 3720 standard vectors and 4 KiB alignment helpers are exact."""
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c(b"\x00" * 32) == 0x8A9136AA
    assert crc32c(b"\xff" * 32) == 0x62A8AB43
    assert crc32c(bytes(range(32))) == 0x46DD794E
    assert crc32c(b"") == 0x00000000

    # Incremental chaining property
    full_msg = b"HELIX-Wave17C-GPUDirect-NVMe-4KiB-Aligned-Stream-0123456789"
    part1 = crc32c(full_msg[:23])
    chained = crc32c(full_msg[23:], init=part1)
    assert chained == crc32c(full_msg)

    # SHA-256 sanity & determinism
    d1 = sha256_digest(full_msg)
    assert len(d1) == 32 and d1 == sha256_digest(bytearray(full_msg))

    # 4 KiB alignment utilities
    assert align_up_4k(0) == PAGE_ALIGNMENT_BYTES
    assert align_up_4k(1) == PAGE_ALIGNMENT_BYTES
    assert align_up_4k(4096) == 4096
    assert align_up_4k(4097) == 8192
    assert align_up_4k(12288) == 12288
    assert is_4k_aligned(0) is True
    assert is_4k_aligned(4096) is True
    assert is_4k_aligned(16384) is True
    assert is_4k_aligned(123) is False
    assert is_4k_aligned(-4096) is False
    with pytest.raises(AlignmentError):
        align_up_4k(-1)


@pytest.mark.parametrize("transport", ["auto", "overlapped_threadpool", "mmap"])
@pytest.mark.parametrize("verify_mode", ["crc32c", "sha256", "both"])
def test_direct_nvme_page_store_real_disk_exactness_and_batch_reads(
    tmp_path: Path,
    transport: str,
    verify_mode: str,
) -> None:
    """Real disk-backed 4 KiB-aligned store preserves byte-exact payloads across all transports & checksum modes."""
    store_path = tmp_path / f"store_{transport}_{verify_mode}.nvme.bin"
    slot_bytes = 8192  # 2 x 4 KiB sectors
    payloads: dict[int, tuple[int, bytes]] = {}
    for pid in range(12):
        bank = BANK_MOE_EXPERT if (pid % 2 == 0) else BANK_COLD_KV
        plen = 1024 + pid * 419  # varied sizes up to max_payload_bytes
        raw = bytes(((pid * 37 + i * 13) & 0xFF) for i in range(plen))
        payloads[pid] = (bank, raw)

    with DirectNVMePageStore(
        store_path,
        page_slot_bytes=slot_bytes,
        transport=transport,
        verify_mode=verify_mode,
        io_workers=4,
    ) as store:
        for pid, (bank, raw) in payloads.items():
            rec = store.write_page(pid, raw, bank_kind=bank)
            assert rec.file_offset == pid * slot_bytes
            assert is_4k_aligned(rec.file_offset)
            assert rec.slot_bytes == slot_bytes
            assert rec.payload_bytes == len(raw)

        # Verify actual file size on disk is strictly 4 KiB-aligned
        disk_size = os.path.getsize(store_path)
        assert disk_size == 12 * slot_bytes
        assert is_4k_aligned(disk_size)

        # Single-page verified reads
        for pid, (bank, raw) in payloads.items():
            got = store.read_page(pid, expected_bank_kind=bank)
            assert got == raw

        # Zero-allocation concurrent batch read_pages_batch_into across worker threads
        exp_ids = [0, 2, 4, 6, 8, 10]
        scratches = [bytearray(slot_bytes) for _ in exp_ids]
        dsts = [bytearray(store.max_payload_bytes) for _ in exp_ids]
        scratch_ids_before = [id(b) for b in scratches]
        dst_ids_before = [id(b) for b in dsts]

        lengths = store.read_pages_batch_into(
            exp_ids, scratches, dsts, expected_bank_kind=BANK_MOE_EXPERT
        )
        assert [id(b) for b in scratches] == scratch_ids_before
        assert [id(b) for b in dsts] == dst_ids_before
        for idx, pid in enumerate(exp_ids):
            assert lengths[idx] == len(payloads[pid][1])
            assert bytes(dsts[idx][: lengths[idx]]) == payloads[pid][1]

        tele = store.telemetry()
        assert tele["page_4k_aligned"] is True
        assert tele["pages_written"] == 12
        assert tele["pages_read"] == 18
        assert tele["checksums_verified"] == 18
        assert tele["checksum_failures"] == 0
        assert tele["zero_copy_readinto_calls"] == 18


def test_fail_closed_negative_controls_comprehensive(tmp_path: Path) -> None:
    """Fail-closed integrity errors on corrupted bytes, bank mismatch, unaligned offset, missing ID, OOB, & cuFile."""
    # 1. Unaligned page_slot_bytes rejected at construction
    with pytest.raises(AlignmentError):
        DirectNVMePageStore(tmp_path / "bad_align.bin", page_slot_bytes=5000)

    # 2. Forcing transport='cufile' on a host without GPUDirect Storage fails closed
    caps = detect_gpudirect_capabilities(probe_cuda=False)
    if not caps.cufile_ready:
        with pytest.raises(GPUDirectUnavailableError):
            DirectNVMePageStore(tmp_path / "no_cufile.bin", transport="cufile")

    # 3. Real disk store negative controls across BOTH CRC32C and SHA-256 verification
    for verify_mode in ("crc32c", "sha256", "both"):
        store_path = tmp_path / f"neg_{verify_mode}.nvme.bin"
        with DirectNVMePageStore(
            store_path, page_slot_bytes=8192, verify_mode=verify_mode, io_workers=2
        ) as store:
            p0 = bytes((i * 7) & 0xFF for i in range(4096))
            p1 = bytes((i * 11 + 3) & 0xFF for i in range(4096))
            store.write_page(0, p0, bank_kind=BANK_MOE_EXPERT)
            store.write_page(1, p1, bank_kind=BANK_COLD_KV)

            # (a) Oversized payload write -> PageOutOfBoundsError
            with pytest.raises(PageOutOfBoundsError):
                store.write_page(2, bytes(store.max_payload_bytes + 1))

            # (b) Negative / missing page ID -> PageNotFoundError
            with pytest.raises(PageNotFoundError):
                store.read_page(-1)
            with pytest.raises(PageNotFoundError):
                store.read_page(42)

            # (c) Unaligned offset & unaligned read size -> AlignmentError
            with pytest.raises(AlignmentError):
                store.read_raw_aligned(123, PAGE_ALIGNMENT_BYTES)
            with pytest.raises(AlignmentError):
                store.read_raw_aligned(0, 1024)
            with pytest.raises(AlignmentError):
                store.read_raw_aligned(-4096, PAGE_ALIGNMENT_BYTES)

            # (d) Out-of-bounds read past EOF & undersized destination buffer -> PageOutOfBoundsError
            with pytest.raises(PageOutOfBoundsError):
                store.read_raw_aligned(store.file_size, PAGE_ALIGNMENT_BYTES)
            with pytest.raises(PageOutOfBoundsError):
                store.read_raw_aligned(0, PAGE_ALIGNMENT_BYTES, dst_buf=bytearray(1024))

            # (e) Bank-kind mismatch -> PageChecksumError
            with pytest.raises(PageChecksumError):
                store.read_page(0, expected_bank_kind=BANK_COLD_KV)

            # (f) Single-byte payload corruption on disk -> PageChecksumError (subclass of NVMeIntegrityError)
            store.corrupt_byte_on_disk(0, PAGE_HEADER_BYTES + 200, xor_mask=0x01)
            with pytest.raises(PageChecksumError) as exc_info:
                store.read_page(0, expected_bank_kind=BANK_MOE_EXPERT)
            assert isinstance(exc_info.value, NVMeIntegrityError)

            # (g) Corrupted header magic on disk -> PageChecksumError
            store.corrupt_byte_on_disk(1, 0, xor_mask=0xFF)
            with pytest.raises(PageChecksumError):
                store.read_page(1, expected_bank_kind=BANK_COLD_KV)

            assert store.checksum_failures >= 3


def test_kimi896_lookahead_predictor_and_misprediction_fail_closed_parity(tmp_path: Path) -> None:
    """LayerLookaheadPredictor supports 896-expert Kimi fan-out & misprediction recovery keeps 0.0 parity + 0 allocs."""
    # Verify Kimi-896 expert lookahead fan-out + 10B KV signature prediction
    kimi_pred = LayerLookaheadPredictor(
        num_layers=4,
        d_model=64,
        experts_per_layer=896,
        kv_pages_per_layer=512,
        kv_sig_dim=32,
        seed=896,
    )
    h_probe = torch.randn((4, 64), generator=torch.Generator().manual_seed(17))
    plan_l2 = kimi_pred.predict_layer(2, h_probe, top_k_experts=8, top_k_kv=6)
    assert plan_l2.layer_idx == 2
    assert len(plan_l2.expert_local_ids) == 8
    assert len(set(plan_l2.expert_local_ids)) == 8
    assert all(0 <= eid < 896 for eid in plan_l2.expert_local_ids)
    assert plan_l2.expert_page_ids == tuple(2 * 896 + eid for eid in plan_l2.expert_local_ids)
    assert len(plan_l2.kv_local_ids) == 6
    assert all(0 <= kid < 512 for kid in plan_l2.kv_local_ids)

    # End-to-end misprediction fallback test on real disk stores
    num_layers = 6
    experts_per_layer = 8
    kv_per_layer = 8
    d_model = 32
    slot_bytes = 4096
    elems = 512  # 2048 bytes payload (< 4032 max)
    gen = torch.Generator().manual_seed(777)

    with (
        DirectNVMePageStore(tmp_path / "mis_exp.bin", page_slot_bytes=slot_bytes) as exp_st,
        DirectNVMePageStore(tmp_path / "mis_kv.bin", page_slot_bytes=slot_bytes) as kv_st,
    ):
        for pid in range(num_layers * experts_per_layer):
            t = (torch.randn((elems,), generator=gen, dtype=torch.float32) * 0.1).contiguous()
            exp_st.write_page(pid, t.view(torch.uint8).numpy().tobytes(), bank_kind=BANK_MOE_EXPERT)
        for pid in range(num_layers * kv_per_layer):
            t = (torch.randn((elems,), generator=gen, dtype=torch.float32) * 0.1).contiguous()
            kv_st.write_page(pid, t.view(torch.uint8).numpy().tobytes(), bank_kind=BANK_COLD_KV)

        ring = PingPongBufferRing(
            max_k_experts=2,
            expert_payload_f32_elems=elems,
            expert_slot_bytes=slot_bytes,
            max_k_kv_pages=2,
            kv_payload_f32_elems=elems,
            kv_slot_bytes=slot_bytes,
            device="cpu",
        )
        pred = LayerLookaheadPredictor(
            num_layers=num_layers,
            d_model=d_model,
            experts_per_layer=experts_per_layer,
            kv_pages_per_layer=kv_per_layer,
            seed=99,
        )
        pf = AsyncNVMeVRAMPrefetcher(exp_st, kv_st, ring, pred, device="cpu")

        # Intentionally mismatch 1 of 2 experts and 2 of 2 KV pages on every layer!
        def predicted_plan(l_idx: int, _h: torch.Tensor) -> LayerPrefetchPlan:
            return LayerPrefetchPlan(
                layer_idx=l_idx,
                expert_local_ids=(0, 1),
                expert_page_ids=(l_idx * experts_per_layer + 0, l_idx * experts_per_layer + 1),
                kv_local_ids=(0, 1),
                kv_page_ids=(l_idx * kv_per_layer + 0, l_idx * kv_per_layer + 1),
            )

        def actual_plan(l_idx: int, _h: torch.Tensor) -> LayerPrefetchPlan:
            return LayerPrefetchPlan(
                layer_idx=l_idx,
                expert_local_ids=(1, 5),
                expert_page_ids=(l_idx * experts_per_layer + 1, l_idx * experts_per_layer + 5),
                kv_local_ids=(2, 3),
                kv_page_ids=(l_idx * kv_per_layer + 2, l_idx * kv_per_layer + 3),
            )

        def compute_fn(
            _l_idx: int, h: torch.Tensor, exp_buf: torch.Tensor, kv_buf: torch.Tensor
        ) -> torch.Tensor:
            e_vec = exp_buf.view(2, elems // d_model, d_model).mean(dim=(0, 1))
            k_vec = kv_buf.view(2, elems // d_model, d_model).mean(dim=(0, 1))
            return h + 0.1 * e_vec + 0.1 * k_vec

        x0 = torch.randn((4, d_model), generator=gen, dtype=torch.float32)
        out_async, tele = pf.run_async_prefetched(
            x0,
            compute_fn,
            num_layers=num_layers,
            top_k_experts=2,
            top_k_kv=2,
            plan_fn=predicted_plan,
            actual_plan_fn=actual_plan,
            verify_vs_sync=True,
        )

        assert out_async.shape == x0.shape
        assert tele.expert_prediction_hit_rate == pytest.approx(0.5)
        assert tele.kv_prediction_hit_rate == pytest.approx(0.0)
        # 1 missed expert + 2 missed KV pages = 3 fallbacks per layer x 6 layers = 18 exact fallbacks!
        assert tele.misprediction_fallbacks == 18
        assert tele.max_abs_diff_vs_sync == 0.0
        assert tele.byte_exact_match is True
        assert tele.steady_state_reallocations == 0
        assert tele.buffer_ptrs_unchanged is True
        assert 1 <= tele.peak_resident_slots <= 2


def test_real_disk_benchmark_overlap_ge_85pct_and_zero_reallocs(tmp_path: Path) -> None:
    """Real disk benchmark proves >= 85% NVMe I/O hidden, 0.0 error, 0 reallocations, & all gates pass."""
    rep = benchmark_gpudirect_nvme_prefetch(
        num_layers=20,
        experts_per_layer=16,
        kv_pages_per_layer=16,
        top_k_experts=2,
        top_k_kv=2,
        page_slot_bytes=16384,
        d_model=256,
        verify_mode="both",
        transport="auto",
        tmp_dir=tmp_path,
        seed=202617,
    )

    gates = rep["gates"]
    assert gates["real_disk_4k_aligned_byte_exact"] is True
    assert gates["io_latency_hidden_ge_85pct"] is True
    assert gates["wall_clock_faster_than_sync"] is True
    assert gates["zero_steady_state_reallocations"] is True
    assert gates["strict_2_slot_ping_pong"] is True
    assert gates["kimi896_and_10b_kv_sub_0p5ms_stall"] is True
    assert gates["all_negative_controls_fail_closed"] is True
    assert gates["all_passed"] is True

    tele = rep["overlap_telemetry"]
    assert tele["io_latency_hidden_pct"] >= 85.0
    assert tele["wall_clock_io_hidden_pct"] >= 70.0
    assert tele["async_wall_ms"] < tele["sync_wall_ms"]
    assert tele["wall_speedup_vs_sync_x"] > 1.15
    assert tele["max_abs_diff_vs_sync"] == 0.0
    assert tele["byte_exact_match"] is True
    assert tele["steady_state_reallocations"] == 0
    assert tele["buffer_ptrs_unchanged"] is True
    assert tele["peak_resident_slots"] == 2
    assert tele["checksums_verified"] == 80


def test_kimi896_and_10b_kv_pcie_gen4_gen5_projections() -> None:
    """Exact PCIe Gen4/Gen5 latency projections verify < 0.5 ms exposed stall for Kimi-896 & 10B KV."""
    kimi = project_kimi896_nvme_streaming_latency()
    assert kimi["num_experts_per_layer"] == 896
    assert kimi["cold_experts_per_layer_nvme"] == 880
    assert is_4k_aligned(kimi["aligned_expert_page_bytes"])
    assert kimi["total_cold_bank_nvme_gib"] < 100.0
    assert kimi["all_profiles_under_stall_gate"] is True
    for prof_name in ("pcie_gen4_x4", "pcie_gen5_x4"):
        p = kimi["profiles"][prof_name]
        assert p["exposed_cold_stall_ms"] < 0.5
        assert p["io_latency_hidden_pct"] >= 85.0
        assert p["exposed_cold_stall_ms"] < p["sync_posix_bounce_ms"]
        assert p["passes_sub_0p5ms_stall_gate"] is True
    # PCIe Gen5 must be strictly faster than Gen4
    assert (
        kimi["profiles"]["pcie_gen5_x4"]["cufile_raw_io_ms"]
        < kimi["profiles"]["pcie_gen4_x4"]["cufile_raw_io_ms"]
    )

    kv10b = project_10b_kv_nvme_streaming_latency()
    assert kv10b["target_tokens"] == 10_000_000_000
    assert is_4k_aligned(kv10b["l0_cold_page_bytes"])
    assert is_4k_aligned(kv10b["l2_group_page_bytes"])
    assert kv10b["all_profiles_under_stall_gate"] is True
    for prof_name in ("pcie_gen4_x4", "pcie_gen5_x4"):
        p = kv10b["profiles"][prof_name]
        assert p["exposed_cold_stall_ms"] < 0.5
        assert p["io_latency_hidden_pct"] >= 85.0
        assert p["passes_sub_0p5ms_stall_gate"] is True

    combined = project_combined_kimi896_and_10b_kv_streaming()
    assert combined["combined_same_layer"]["all_profiles_under_stall_gate"] is True
    for prof_name in ("pcie_gen4_x4", "pcie_gen5_x4"):
        assert combined["combined_same_layer"]["profiles"][prof_name]["joint_exposed_cold_stall_ms"] < 0.5


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both new Wave 17C files MUST use strict LF (zero \\r) and contain zero unregistered HELIX_* tokens."""
    repo_root = Path(__file__).resolve().parents[1]
    mod_path = repo_root / "qwen_learning" / "gpudirect_async_nvme_prefetch.py"
    test_path = repo_root / "tests" / "test_gpudirect_async_nvme_prefetch.py"
    token_re = re.compile(r"HELIX_[A-Z0-9_]+")

    for p in (mod_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {p}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {p}"

    mod_text = mod_path.read_text(encoding="utf-8")
    assert token_re.findall(mod_text) == [], f"Unexpected HELIX_* tokens in {mod_path}: {token_re.findall(mod_text)}"
