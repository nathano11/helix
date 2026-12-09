"""Wave 11C tests: 1-Billion-Token 4-Level Fractal `Lambda_24-KV` + `p`-adic Ultrametric Pyramid.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=2`) while proving:
  1. Exact 1,000,000,000-token resident RAM budget `<= 3.5 GiB` (`L3 ~0.42 GiB + L2 ~1.58 GiB +
     L1 ~0.84 GiB + L0 ~0.25 GiB`), `>= 5,450x` RAM compression vs FP16, `4 KiB`-aligned NVMe pages,
     and honest single-node vs parallel corpus prefill-time & NVMe-size estimates.
  2. 100% cold NVMe needle recall through all 4 levels (`L3 -> L2 -> L1 -> os.pread -> L0 E8-KV`)
     with forced eviction of BOTH `L2` and `L1` warm caches, `>= 0.995` exact E8-KV value re-hydration
     cosine, genuine `Lambda_24-tANS` L3 compression, and fast warm retrieval latency.
  3. `ParallelCorpusKVIndexer` concurrent multi-shard indexing with deterministic document manifest
     and 100% cold needle recall, plus `AsyncNVMeL2PageStore` parallel `>= 8`-group `os.pread` round-trip.
  4. Strict LF (`\n`, zero `\r`) endings across both Wave 11C files.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from qwen_learning.billion_token_kv_pyramid import (
    AsyncNVMeL2PageStore,
    BillionTokenKVConfig,
    BillionTokenKVPyramid,
    ParallelCorpusKVIndexer,
    estimate_billion_token_budget,
)
from qwen_learning.blackwell_kv_kernel import (
    fwht_torch,
    pack_v_e8_phi_shell,
    unpack_v_e8_phi_shell,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_1_billion_token_resident_ram_budget_gate_and_honest_estimator() -> None:
    bud = estimate_billion_token_budget(
        target_tokens=1_000_000_000,
        full_attn_layers=10,
        num_kv_heads=2,
        head_dim=256,
        single_node_prefill_tok_per_s=4_000.0,
        parallel_corpus_workers=16,
    )
    assert bud["target_tokens"] == 1_000_000_000
    assert bud["l3_block_size"] == 4096
    assert bud["l3_blocks_per_stream"] == 244_141
    assert bud["l2_blocks_per_stream"] == 15_625_000

    # Strict <= 3.5 GiB resident RAM gate and ~0.42 GiB L3 super-centroid budget
    assert bud["passes_ram_gate"] is True, bud
    assert bud["total_resident_ram_gib"] <= 3.5, bud
    assert 0.35 <= bud["l3_total_ram_gib"] <= 0.48, bud
    assert 1.20 <= bud["l2_warm_ram_gib"] <= 1.75, bud
    assert 0.75 <= bud["l1_warm_ram_gib"] <= 0.90, bud
    assert 0.20 <= bud["l0_hot_e8_ram_gib"] <= 0.28, bud
    assert bud["ram_compression_vs_fp16_x"] >= 5450.0, bud

    # 4 KiB NVMe page alignment on both L0+L1 exact pages and paged L2 group pages
    assert bud["nvme_l0_page_bytes_per_layer"] == 12_288
    assert bud["nvme_l0_page_4k_aligned"] is True
    assert bud["nvme_l2_group_page_bytes_per_layer"] == 69_632
    assert bud["nvme_l2_group_4k_aligned"] is True
    assert bud["fits_4tb_nvme"] is True

    # Honest prefill-time accounting: 1B tokens is compute-bound on 1 node, scales with parallel corpus workers
    assert bud["single_node_prefill_hours"] > 50.0
    assert bud["parallel_corpus_prefill_hours"] < bud["single_node_prefill_hours"] / 10.0
    assert bud["nvme_sequential_write_minutes"] > 1.0
    assert bud["prefill_bottleneck"] == "compute_bound_not_nvme_bound"

    cfg = BillionTokenKVConfig()
    assert cfg.l3_block_size == 4096
    assert cfg.nvme_l0_page_bytes == 12_288
    assert cfg.nvme_l2_group_page_bytes == 69_632
    assert cfg.gqa_group == 8


def test_2_100pct_cold_nvme_needle_recall_through_all_4_levels_and_warm_latency(tmp_path: Path) -> None:
    torch.manual_seed(1102)
    cfg = BillionTokenKVConfig(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        l3_l2_ratio=8,              # 8 x 64 = 512 tokens per L3 super-block -> 16 L3 blocks for 8,192 tokens
        l2_block_size=64,
        l1_block_size=4,
        l3_leech_tile_blocks=8,     # 2 genuine Lambda_24-tANS L3 tiles
        l3_padic_arity=4,
        l3_padic_leaf_size=4,
        l2_warm_max_groups=2,       # Strict tiny L2 warm LRU -> guarantees old L2 groups evict to NVMe!
        l1_warm_max_blocks=4,       # Strict tiny L1 warm LRU -> guarantees old L1 pages evict to NVMe!
        l0_hot_window_tokens=128,   # Strict tiny L0 hot window -> all needles live strictly on NVMe!
        n_sinks=4,
        top_m_l3=3,
        top_m_l2=4,
        top_m_l1=4,
        top_b_distant=16,
    )

    n_tokens = 8192
    k_all = torch.randn((2, n_tokens, 256), dtype=torch.float32) * 0.45
    v_all = torch.randn((2, n_tokens, 256), dtype=torch.float32) * 0.45

    # Plant 4 distinct needles across 4 different archived L3 super-blocks (ALL strictly evicted from L0, L1, L2!)
    needle_positions = (137, 2195, 4877, 7311)
    needle_keys: dict[int, torch.Tensor] = {}
    needle_vals: dict[int, torch.Tensor] = {}
    for pos in needle_positions:
        nk = torch.randn((2, 256), dtype=torch.float32) * 2.8
        nv = torch.randn((2, 256), dtype=torch.float32) * 3.0
        k_all[:, pos, :] = nk
        v_all[:, pos, :] = nv
        needle_keys[pos] = nk
        needle_vals[pos] = nv

    with BillionTokenKVPyramid(cfg, nvme_dir=tmp_path / "pyr_4level") as pyr:
        for s0 in range(0, n_tokens, 1024):
            pyr.append_tokens(k_all[:, s0 : s0 + 1024, :], v_all[:, s0 : s0 + 1024, :])
        pyr.flush()

        assert pyr.num_l3_blocks == n_tokens // cfg.l3_block_size
        assert pyr.num_l2_blocks == n_tokens // cfg.l2_block_size
        assert pyr.l3_tans_tiles_compressed == 2
        ram = pyr.resident_ram_bytes()
        assert ram["l3_leech24_tans_bytes"] > 0
        assert ram["l3_pending_bytes"] == 0
        assert ram["nvme_l0_archive_bytes"] == (n_tokens // 64) * 12_288
        assert ram["nvme_l2_archive_bytes"] == pyr.num_l3_blocks * cfg.nvme_l2_group_page_bytes
        assert ram["total_resident_bytes"] < ram["nvme_l0_archive_bytes"]

        # Verify 100% cold NVMe needle recall through ALL 4 levels (L3 -> L2 NVMe -> L1 -> L0 NVMe)!
        recalled_total = 0
        queries_total = 0
        for pos in needle_positions:
            pyr.evict_all_warm_caches()
            q = needle_keys[pos].repeat_interleave(8, dim=0)  # (16, 256)
            l2_reads_before = pyr.nvme_l2.pread_calls
            l0_reads_before = pyr.nvme_l0.pread_calls

            out, tel = pyr.retrieve_and_attend(q, force_torch=True)

            # Both paged L2 and exact L0 NVMe stores MUST have served cold os.pread calls!
            assert pyr.nvme_l2.pread_calls > l2_reads_before
            assert pyr.nvme_l0.pread_calls > l0_reads_before
            exp_l3 = pos // cfg.l3_block_size
            exp_l2 = pos // cfg.l2_block_size
            assert exp_l3 in tel["l2_nvme_groups_paged_in"], tel
            assert exp_l2 in tel["nvme_l0_pages_paged_in"], tel
            assert out.shape == (16, 256)
            assert bool(torch.isfinite(out).all().item())
            assert all(all(idx >= cfg.n_sinks for idx in row) for row in tel["selected_distant_global_ids"])

            for hi in range(16):
                queries_total += 1
                if pos in tel["selected_distant_global_ids"][hi]:
                    recalled_total += 1

            # Verify exact value re-hydration through all 4 levels -> E8-KV Flash-Decode -> inverse FWHT
            target_v = needle_vals[pos].repeat_interleave(8, dim=0)
            cos_raw = float(F.cosine_similarity(out, target_v, dim=-1).mean().item())
            assert cos_raw >= 0.80, f"Expected >=0.80 raw needle value cosine at pos={pos}, got {cos_raw:.4f}"

            assert pyr.v_codebook is not None
            vc_n, vs_n, _, _ = pack_v_e8_phi_shell(
                fwht_torch(needle_vals[pos]), codebook=pyr.v_codebook, shell_radii=pyr.v_shell_radii
            )
            e8_target_v = fwht_torch(unpack_v_e8_phi_shell(vc_n, vs_n, pyr.v_codebook)).repeat_interleave(8, dim=0)
            cos_e8 = float(F.cosine_similarity(out, e8_target_v, dim=-1).mean().item())
            assert cos_e8 >= 0.995, f"Expected >=0.995 exact E8-KV needle cosine at pos={pos}, got {cos_e8:.4f}"

        assert recalled_total == queries_total, f"Expected 100% cold 4-level needle recall, got {recalled_total}/{queries_total}"

        # Warm retrieval latency measurement (L2 & L1 caches warm for the queried needle)
        q_bench = needle_keys[needle_positions[1]].repeat_interleave(8, dim=0)
        pyr.retrieve_and_attend(q_bench, force_torch=True)  # warmup
        samples = sorted(pyr.retrieve_and_attend(q_bench, force_torch=True)[1]["retrieval_ms"] for _ in range(7))
        median_ret_ms = samples[len(samples) // 2]
        assert median_ret_ms < 5.0, f"Expected warm 4-level retrieval < 5.0 ms on CPU, got {median_ret_ms:.3f} ms ({samples})"


def test_3_parallel_corpus_kv_indexer_and_l2_nvme_parallel_pread(tmp_path: Path) -> None:
    torch.manual_seed(1103)
    cfg = BillionTokenKVConfig(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        l3_l2_ratio=8,
        l2_block_size=64,
        l1_block_size=4,
        l3_leech_tile_blocks=8,
        l2_warm_max_groups=2,
        l1_warm_max_blocks=4,
        l0_hot_window_tokens=128,
        top_m_l3=3,
        top_m_l2=4,
        top_m_l1=4,
        top_b_distant=16,
    )

    # 1. Parallel multi-shard corpus indexing across 4 workers (8 shards x 1,024 tokens = 8,192 tokens)
    shards: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    planted: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    needle_shards = {0: 193, 3: 411, 6: 677}
    for s_idx in range(8):
        k_s = torch.randn((2, 1024, 256), dtype=torch.float32) * 0.45
        v_s = torch.randn((2, 1024, 256), dtype=torch.float32) * 0.45
        if s_idx in needle_shards:
            local_pos = needle_shards[s_idx]
            nk = torch.randn((2, 256), dtype=torch.float32) * 2.8
            nv = torch.randn((2, 256), dtype=torch.float32) * 3.0
            k_s[:, local_pos, :] = nk
            v_s[:, local_pos, :] = nv
            planted[s_idx * 1024 + local_pos] = (nk, nv)
        shards.append((f"corpus_doc_{s_idx:02d}", k_s, v_s))

    indexer = ParallelCorpusKVIndexer(cfg, max_workers=4)
    # Honest negative check: 512-token L3 blocks (8x denser than 4,096:1) exceed 3.5 GiB at 1B tokens!
    est_dense = indexer.estimate_corpus_budget(target_tokens=1_000_000_000, parallel_corpus_workers=32)
    assert est_dense["passes_ram_gate"] is False
    # Production 4,096:1 config passes <= 3.5 GiB gate cleanly
    est_prod = ParallelCorpusKVIndexer(BillionTokenKVConfig(), max_workers=32).estimate_corpus_budget(
        target_tokens=1_000_000_000
    )
    assert est_prod["passes_ram_gate"] is True
    assert est_prod["parallel_corpus_workers"] == 32

    pyr, report = indexer.index_shards(shards, nvme_dir=tmp_path / "parallel_corpus")
    try:
        assert report["num_shards"] == 8
        assert report["workers_used"] == 4
        assert report["total_tokens_indexed"] == 8192
        assert len(report["doc_manifest"]) == 8
        assert report["doc_manifest"][0]["start_token"] == 0
        assert report["doc_manifest"][-1]["end_token"] == 8192

        for g_pos, (nk, _nv) in planted.items():
            pyr.evict_all_warm_caches()
            q = nk.repeat_interleave(8, dim=0)
            _, tel = pyr.retrieve_and_attend(q, force_torch=True)
            recalled = sum(1 for row in tel["selected_distant_global_ids"] if g_pos in row)
            assert recalled == 16, f"Expected 16/16 heads to recall parallel-indexed needle {g_pos}, got {recalled}/16"
    finally:
        pyr.close()

    # 2. Concurrent >= 8-group AsyncNVMeL2PageStore round-trip + strict LF hygiene check
    l2_store_path = tmp_path / "l2_parallel_test.nvme.bin"
    written: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with AsyncNVMeL2PageStore(cfg, path=l2_store_path) as store:
        for gid in range(10):
            s_g = torch.randint(0, 256, (2, cfg.l3_l2_ratio, 32), dtype=torch.uint8)
            c_g = (torch.randn((2, cfg.l3_l2_ratio, 256)) * 0.5).to(torch.float16)
            store.write_group(gid, s_g, c_g)
            written[gid] = (s_g, c_g)

        assert store.num_groups == 10
        assert (store.page_bytes % 4096) == 0
        req = [9, 0, 7, 2, 5, 1, 8, 3, 6, 4]
        loaded = store.read_groups_async(req, device="cpu")
        assert sorted(loaded.keys()) == sorted(req)
        assert store.pread_calls == 10
        for gid in req:
            assert torch.equal(loaded[gid][0], written[gid][0])
            assert torch.equal(loaded[gid][1], written[gid][1])

    for rel in ("qwen_learning/billion_token_kv_pyramid.py", "tests/test_billion_token_kv_pyramid.py"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
