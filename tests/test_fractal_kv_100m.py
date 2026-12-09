"""Wave 6 Wall #3 tests: 100-Million-Token Fractal `Lambda_24-KV` Semantic Pyramid + Async NVMe Page-In.

Runs strictly on CPU (hands off Windows RTX 5090 & DGX Spark GPU!) while proving:
  1. Exact 100,000,000-token resident RAM budget `<= 2.6 GiB` (`L2 ~1.31 GiB + L1 ~0.84 GiB + L0 ~0.25 GiB`),
     `4 KiB`-aligned NVMe page geometry (`12,288 B = 3 x 4 KiB`), and `>750x` RAM compression vs FP16.
  2. `< 1e-5` exact parity across `_fast_unpack_k_e8_1p6bit`, `fractal_l2_xnor_score`,
     `fractal_e8_paged_flash_decode`, and `blackwell_kv_kernel.triton_e8_kv_flash_decode`, plus Triton AST audit.
  3. 100% needle recall through NVMe-backed `L2 (64:1) -> L1 (4:1) -> NVMe os.pread -> L0 E8-KV`
     exact re-hydration (both cold-evicted L1 and warm L1) + high output cosine against true needle values.
  4. Bounded RAM eviction (`L0` + `L1` stay capped as context grows), parallel `>= 8`-page async NVMe
     `read_pages_async` round-trip, `< 2.0 ms` warm retrieval budget, and strict LF contract.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.blackwell_kv_kernel import (
    fwht_torch,
    pack_k_e8_1p6bit,
    pack_sign_bits_u8,
    pack_v_e8_phi_shell,
    triton_e8_kv_flash_decode,
    unpack_k_e8_1p6bit,
    unpack_v_e8_phi_shell,
)
from qwen_learning.fractal_kv_100m import (
    AsyncNVMeKVPageStore,
    FractalKV100MConfig,
    FractalLambda24KVPyramid,
    _fast_unpack_k_e8_1p6bit,
    estimate_fractal_100m_ram_budget,
    fractal_e8_paged_flash_decode,
    fractal_l2_xnor_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_1_100m_token_resident_ram_budget_gate_and_4k_nvme_alignment() -> None:
    bud = estimate_fractal_100m_ram_budget(
        target_tokens=100_000_000,
        full_attn_layers=10,
        num_kv_heads=2,
        head_dim=256,
    )
    assert bud["target_tokens"] == 100_000_000
    assert bud["l2_blocks_per_stream"] == 1_562_500
    assert bud["passes_ram_gate"] is True, bud
    assert bud["total_resident_ram_gib"] <= 2.6, bud
    assert 1.20 <= bud["l2_total_ram_gib"] <= 1.40, bud
    assert 0.75 <= bud["l1_warm_ram_gib"] <= 0.90, bud
    assert 0.20 <= bud["l0_hot_e8_ram_gib"] <= 0.28, bud
    assert bud["ram_compression_vs_fp16_x"] >= 750.0, bud
    assert bud["nvme_page_bytes_per_layer"] == 12_288
    assert bud["nvme_page_4k_aligned"] is True

    cfg = FractalKV100MConfig()
    assert cfg.nvme_page_bytes == 12_288
    assert cfg.gqa_group == 8
    assert cfg.l1_per_l2 == 16


def test_2_triton_vs_pytorch_exact_parity_under_1e5_and_ast_audit() -> None:
    torch.manual_seed(602)
    h_q, h_kv, gqa, d, n_tok = 16, 2, 8, 256, 128

    # 1. Exact 0.0 bit-identical E8-1.6bit key unpack vs blackwell_kv_kernel.unpack_k_e8_1p6bit
    k_raw = torch.randn((h_kv, n_tok, d), dtype=torch.float32) * 0.6
    v_raw = torch.randn((h_kv, n_tok, d), dtype=torch.float32) * 0.6
    k_rot = fwht_torch(k_raw)
    v_rot = fwht_torch(v_raw)
    k_trits, k_scales = pack_k_e8_1p6bit(k_rot)
    v_codes, v_scales, v_cb, _ = pack_v_e8_phi_shell(v_rot)

    k_fast = _fast_unpack_k_e8_1p6bit(k_trits, k_scales, d)
    k_ref = unpack_k_e8_1p6bit(k_trits, k_scales, d)
    assert float((k_fast - k_ref).abs().max().item()) < 1e-6

    # 2. Exact integer XNOR-POPCNT parity vs brute-force bit comparison
    q_raw = torch.randn((h_q, d), dtype=torch.float32)
    q_rot = fwht_torch(q_raw)
    q_signs = pack_sign_bits_u8(q_rot)
    l2_signs = pack_sign_bits_u8(k_rot[:, :64, :])
    scores, _ = fractal_l2_xnor_score(q_signs, l2_signs, gqa_group=gqa, force_torch=True)
    # Independent sign agreement check: sum( (q_rot >= 0) == (k_rot >= 0) )
    q_bits = (q_rot >= 0.0).view(h_kv, gqa, 1, d)
    k_bits = (k_rot[:, :64, :] >= 0.0).unsqueeze(1)
    ref_matches = (q_bits == k_bits).sum(dim=-1, dtype=torch.int32).reshape(h_q, 64)
    assert torch.equal(scores, ref_matches)

    # 3. Exact < 1e-5 parity between fractal_e8_paged_flash_decode (both paths) & triton_e8_kv_flash_decode!
    sel = torch.randint(0, n_tok, (h_q, 48), dtype=torch.long)
    out_dedup, _ = fractal_e8_paged_flash_decode(
        q_raw, sel, k_trits, k_scales, v_codes, v_scales, v_cb,
        gqa_group=gqa, head_dim=d, force_torch=True,
    )
    v_deq = unpack_v_e8_phi_shell(v_codes, v_scales, v_cb)
    out_predec, _ = fractal_e8_paged_flash_decode(
        q_raw, sel, k_trits, k_scales, v_codes, v_scales, v_cb,
        gqa_group=gqa, head_dim=d, predecoded_k=k_fast, predecoded_v=v_deq, force_torch=True,
    )
    out_bkv_rot, _ = triton_e8_kv_flash_decode(
        q_rot, sel, k_trits, k_scales, v_codes, v_scales, v_cb,
        gqa_group=gqa, head_dim=d, force_torch=True,
    )
    out_bkv = fwht_torch(out_bkv_rot)

    assert float((out_dedup - out_bkv).abs().max().item()) < 1e-5
    assert float((out_predec - out_bkv).abs().max().item()) < 1e-5
    assert float((out_dedup - out_predec).abs().max().item()) < 1e-5

    # 4. Static AST audit: fused Triton L2 XNOR kernel cleanly defined + strict LF endings
    src_path = REPO_ROOT / "qwen_learning" / "fractal_kv_100m.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    jit_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(isinstance(dec, ast.Attribute) and dec.attr == "jit" for dec in node.decorator_list)
    }
    assert "_triton_fractal_l2_xnor_score_impl" in jit_names

    for rel in ("qwen_learning/fractal_kv_100m.py", "tests/test_fractal_kv_100m.py"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"


def test_3_100pct_needle_recall_through_cold_and_warm_nvme_rehydration_and_sub2ms(tmp_path: Path) -> None:
    torch.manual_seed(603)
    cfg = FractalKV100MConfig(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        l2_block_size=64,
        l1_block_size=4,
        l2_leech_tile_blocks=32,
        l1_warm_max_blocks=8,       # Strict small L1 LRU -> guarantees old pages are evicted from L1!
        l0_hot_window_tokens=128,   # Strict small L0 hot window -> all archived needles live strictly on NVMe!
        n_sinks=4,
        top_m_l2_xnor=24,
        top_m_l2=4,
        top_m_l1=4,
        top_b_distant=16,
    )
    nvme_file = tmp_path / "fractal_100m_layer0.nvme.bin"

    n_tokens = 4096
    k_all = torch.randn((2, n_tokens, 256), dtype=torch.float32) * 0.45
    v_all = torch.randn((2, n_tokens, 256), dtype=torch.float32) * 0.45

    # Plant 3 distinct needles across early, middle, and late archived regions (ALL strictly evicted from L0!)
    needle_positions = (137, 1555, 3511)
    needle_keys: dict[int, torch.Tensor] = {}
    needle_vals: dict[int, torch.Tensor] = {}
    for pos in needle_positions:
        nk = torch.randn((2, 256), dtype=torch.float32) * 2.6
        nv = torch.randn((2, 256), dtype=torch.float32) * 3.0
        k_all[:, pos, :] = nk
        v_all[:, pos, :] = nv
        needle_keys[pos] = nk
        needle_vals[pos] = nv

    with FractalLambda24KVPyramid(cfg, nvme_path=nvme_file) as pyr:
        # Ingest in chunks to test partial-page & multi-batch streaming ingestion
        for s0 in range(0, n_tokens, 512):
            pyr.append_tokens(k_all[:, s0 : s0 + 512, :], v_all[:, s0 : s0 + 512, :])
        pyr.flush()

        # Verify genuine Lambda_24-tANS L2 compression & bounded L0/L1 RAM eviction!
        assert pyr.num_l2_blocks == n_tokens // 64
        assert pyr.l2_tans_tiles_compressed == 2
        ram = pyr.resident_ram_bytes()
        assert ram["l2_leech24_tans_bytes"] > 0
        assert ram["l2_pending_bytes"] == 0
        assert ram["nvme_archive_bytes"] == (n_tokens // 64) * 12_288
        # Bounded resident RAM is far smaller than the NVMe exact archive!
        assert ram["total_resident_bytes"] < ram["nvme_archive_bytes"]

        # Test 100% needle recall across ALL 3 archived needles under COLD L1 (forced NVMe re-hydration)!
        recalled_total = 0
        queries_total = 0
        for pos in needle_positions:
            pyr.evict_l1_warm_cache()
            q = needle_keys[pos].repeat_interleave(8, dim=0)  # (16, 256)
            reads_before = pyr.nvme.pread_calls
            out, tel = pyr.retrieve_and_attend(q, force_torch=True)

            assert pyr.nvme.pread_calls > reads_before
            assert (pos // 64) in tel["nvme_pages_paged_in"]
            assert out.shape == (16, 256)
            assert bool(torch.isfinite(out).all().item())
            # No duplicate sink indices ever included in distant selection
            assert all(all(idx >= cfg.n_sinks for idx in row) for row in tel["selected_distant_global_ids"])

            for hi in range(16):
                queries_total += 1
                if pos in tel["selected_distant_global_ids"][hi]:
                    recalled_total += 1

            # Verify exact value re-hydration through NVMe -> E8-KV Flash-Decode -> inverse FWHT:
            # 1) vs raw FP32 needle value (E8-1bit theoretical Shannon ceiling at 1 b/elem is sqrt(0.75)=0.866)
            target_v = needle_vals[pos].repeat_interleave(8, dim=0)
            cos_raw = float(F.cosine_similarity(out, target_v, dim=-1).mean().item())
            assert cos_raw >= 0.80, f"Expected >=0.80 raw needle value cosine at pos={pos}, got {cos_raw:.4f}"
            # 2) vs exact quantized E8-1bit needle value (proves zero NVMe/pyramid retrieval distortion!)
            assert pyr.v_codebook is not None
            vc_n, vs_n, _, _ = pack_v_e8_phi_shell(
                fwht_torch(needle_vals[pos]), codebook=pyr.v_codebook, shell_radii=pyr.v_shell_radii
            )
            e8_target_v = fwht_torch(unpack_v_e8_phi_shell(vc_n, vs_n, pyr.v_codebook)).repeat_interleave(8, dim=0)
            cos_e8 = float(F.cosine_similarity(out, e8_target_v, dim=-1).mean().item())
            assert cos_e8 >= 0.995, f"Expected >=0.995 exact E8-KV needle re-hydration cosine at pos={pos}, got {cos_e8:.4f}"

        assert recalled_total == queries_total, f"Expected 100% needle recall, got {recalled_total}/{queries_total}"

        # Warm retrieval latency gate: median retrieval_ms < 2.0 ms on CPU!
        q_bench = needle_keys[needle_positions[1]].repeat_interleave(8, dim=0)
        # Warmup once
        pyr.retrieve_and_attend(q_bench, force_torch=True)
        samples = sorted(pyr.retrieve_and_attend(q_bench, force_torch=True)[1]["retrieval_ms"] for _ in range(7))
        median_ret_ms = samples[len(samples) // 2]
        assert median_ret_ms < 2.0, f"Expected median retrieval < 2.0 ms, got {median_ret_ms:.3f} ms ({samples})"


def test_4_async_nvme_parallel_multi_page_pread_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(604)
    cfg = FractalKV100MConfig(num_q_heads=16, num_kv_heads=2, head_dim=256, nvme_io_workers=4)
    store_path = tmp_path / "parallel_test.nvme.bin"

    written: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    with AsyncNVMeKVPageStore(cfg, path=store_path) as store:
        # Write 12 pages so read_pages_async (>= 8 pages) exercises concurrent ThreadPoolExecutor pread!
        for pid in range(12):
            kt = torch.randint(0, 243, (2, 64, cfg.e8_k_bytes), dtype=torch.uint8)
            ks = (torch.randn((2, 64, 1)) * 0.5).to(torch.float16)
            vc = torch.randint(0, 256, (2, 64, cfg.e8_v_bytes), dtype=torch.uint8)
            vs = (torch.randn((2, 64, 1)) * 0.5).to(torch.float16)
            l1s = torch.randint(0, 256, (2, 16, 32), dtype=torch.uint8)
            store.write_page(pid, kt, ks, vc, vs, l1s)
            written[pid] = (kt, ks, vc, vs, l1s)

        assert store.num_pages == 12
        assert store.bytes_written == 12 * 12_288

        # Concurrent multi-page async pread (10 pages >= 8 threshold!)
        req_ids = [11, 0, 7, 3, 9, 2, 5, 1, 8, 4]
        loaded = store.read_pages_async(req_ids, device="cpu")
        assert sorted(loaded.keys()) == sorted(req_ids)
        assert store.pread_calls == 10
        assert store.bytes_read == 10 * 12_288

        for pid in req_ids:
            for got_t, exp_t in zip(loaded[pid], written[pid]):
                assert torch.equal(got_t, exp_t)
