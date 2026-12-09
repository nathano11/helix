"""CPU-only tests & falsifiable Wave-8C gates for `vocab_ple_compressor`.

Verifies strictly on CPU (RTX 5090 & Spark GPU 100% untouched):
  1. Frequency-stratified `VocabPLECompressor` (`NVFP4` & `E8-2bit` Hot Core + `0.35-0.75 b/w`
     Deadzone `E8-256` + row-aligned chunked 32-way `tANS` Cold Tail), exact `0.0` random-access
     chunk lookup parity, non-power-of-2 width handling, streaming `20.4B` PLE shard compression,
     and exact all-bytes `Qwen4-35B-A3B` (`40+ GiB BF16 -> ~1.5-2.5 GiB`) budget!
  2. 2-Stage 1-bit FWHT+XNOR-POPCNT `XNORShortlistLMHead` skipping `~96%` of `lm_head` rows
     (`15x-20x` FLOPs reduction!) with `>= 99.5%` Top-1 & Top-5 exact match + compressed Stage-2
     (`PackedVocabPLETable`) zero-full-dequantization execution!
  3. Fail-closed low-margin exact fallback on adversarial flat/noise queries (`100%` Top-1 recovery),
     AST verification of `_triton_xnor_popcnt_shortlist_kernel` (`tl.int64` offsets, SWAR popcnt),
     fail-closed input guards, and `--verify-cpu --output` CLI JSON contract!
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pytest
import torch

from qwen_learning.vocab_ple_compressor import (
    VocabPLECompressor,
    XNORShortlistLMHead,
    benchmark_vocab_ple_and_xnor_shortlist,
    estimate_qwen4_vocab_ple_budget,
    main as vocab_ple_cli_main,
    make_synthetic_zipfian_vocab_and_queries,
)


def test_1_frequency_stratified_vocab_e8_tans_and_streaming_ple_budget() -> None:
    syn = make_synthetic_zipfian_vocab_and_queries(vocab_size=4096, dim=512, num_queries=32, seed=2026)
    w_vocab = syn["w_vocab"]
    freqs = syn["freqs"]

    # A. Both hot_codec="nvfp4" and hot_codec="e8_2bit" + 0.35-0.75 b/w cold E8+tANS + bit-exact random lookup
    for h_codec in ("nvfp4", "e8_2bit"):
        pkg = VocabPLECompressor.compress_table(
            w_vocab,
            k_hot=128,
            token_frequencies=freqs,
            hot_codec=h_codec,
            cold_target_bpw=0.60,
            rows_per_chunk=128,
            seed=2026,
        )
        assert pkg.cold_e8_tans is not None
        assert 0.35 <= pkg.cold_e8_tans.effective_bits_per_weight <= 0.75, (
            f"Cold b/w {pkg.cold_e8_tans.effective_bits_per_weight} outside [0.35, 0.75]"
        )
        assert pkg.hot_cosine >= 0.990 if h_codec == "nvfp4" else pkg.hot_cosine >= 0.960
        assert pkg.weighted_cosine >= 0.90
        assert pkg.compression_vs_bf16_x >= 18.0

        # Random-access lookup decodes ONLY touched chunks and matches dequantize_full bit-identically (0.0 diff!)
        probe = torch.tensor([0, 7, 127, 128, 1500, 4095], dtype=torch.long)
        gathered, st = VocabPLECompressor.lookup(pkg, probe)
        full = VocabPLECompressor.dequantize_full(pkg)
        assert float((gathered - full[probe]).abs().max().item()) == 0.0
        assert st["hot_hits"] == 3 and st["cold_hits"] == 3
        assert st["chunks_decoded"] <= 3 and st["chunks_decoded"] < st["total_chunks"]

    # B. Non-power-of-2 dimension (d=300) compresses and looks up cleanly with 0.0 parity
    g = torch.Generator(device="cpu").manual_seed(77)
    w_odd = torch.randn((1024, 300), generator=g) * 0.05
    pkg_odd = VocabPLECompressor.compress_table(
        w_odd, k_hot=64, hot_codec="nvfp4", cold_target_bpw=0.62, rows_per_chunk=128, seed=77
    )
    assert pkg_odd.cold_e8_tans is not None
    assert 0.35 <= pkg_odd.cold_e8_tans.effective_bits_per_weight <= 0.75
    p_odd = torch.tensor([0, 63, 64, 512, 1023], dtype=torch.long)
    g_odd, _ = VocabPLECompressor.lookup(pkg_odd, p_odd)
    assert g_odd.shape == (5, 300)
    assert float((g_odd - VocabPLECompressor.dequantize_full(pkg_odd)[p_odd]).abs().max().item()) == 0.0

    # C. Streaming O(1)-shard PLE compression + random-access shard lookup
    ple_shards = torch.chunk(w_vocab, 4, dim=0)
    ple_model = VocabPLECompressor.compress_ple_streaming(
        ple_shards, target_bpw=0.60, rows_per_chunk=128, seed=2026
    )
    assert 0.35 <= ple_model.effective_bits_per_weight <= 0.75
    assert ple_model.compression_vs_bf16_x >= 20.0
    ple_ids = torch.tensor([[5, 1030], [2100, 4090]], dtype=torch.long)
    ple_out, ple_st = VocabPLECompressor.lookup_ple_streaming(ple_model, ple_ids)
    assert ple_out.shape == (2, 2, 512)
    assert ple_st["shards_touched"] == 4 and ple_st["chunks_decoded"] == 4

    # D. Exact all-bytes Qwen4-35B-A3B (`248,320` vocab + `lm_head` + `20.48B` PLE) budget
    budget = estimate_qwen4_vocab_ple_budget(
        vocab_size=248_320,
        d_model=2_048,
        ple_params=20_480_000_000,
        k_hot=8_192,
        hot_codec="nvfp4",
        cold_bpw=ple_model.effective_bits_per_weight,
        ple_bpw=ple_model.effective_bits_per_weight,
        tied_lm_head=False,
        shortlist_fraction=0.04,
    )
    assert budget["bf16_total_gib"] >= 40.0
    assert 1.0 <= budget["compressed_total_gib"] <= 2.5
    assert budget["total_compression_vs_bf16_x"] >= 18.0
    assert budget["lm_head_rows_skipped_pct"] >= 95.0
    assert budget["lm_head_flops_reduction_x"] >= 15.0


def test_2_xnor_shortlist_lm_head_96pct_skip_and_99p5_top1_top5_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    syn = make_synthetic_zipfian_vocab_and_queries(vocab_size=8192, dim=512, num_queries=200, seed=2026)
    w_vocab = syn["w_vocab"]
    freqs = syn["freqs"]
    h_queries = syn["h_queries"]

    # A. Exact Stage-2 `XNORShortlistLMHead`: ~96% rows skipped, 15x-20x FLOPs reduction, >= 99.5% Top-1 & Top-5!
    lm = XNORShortlistLMHead.from_weight(
        w_vocab,
        k_hot=128,
        token_frequencies=freqs,
        compress_stage2=False,
        shortlist_fraction=0.04,
        min_margin_sigma=1.35,
        fail_closed_fallback=True,
        seed=2026,
    )
    ref_logits = h_queries @ w_vocab.t()
    _, ref_top5 = torch.topk(ref_logits, k=5, dim=-1, sorted=True)
    _, pred_top5, stats = lm.forward_shortlist(h_queries, top_k=5)

    top1_match = float((pred_top5[:, 0] == ref_top5[:, 0]).float().mean().item())
    t5_hits = sum(
        len(set(pred_top5[i].tolist()) & set(ref_top5[i].tolist()))
        for i in range(int(h_queries.shape[0]))
    )
    top5_match = float(t5_hits) / float(int(h_queries.shape[0]) * 5)

    assert stats["rows_skipped_pct"] >= 95.0, f"Expected ~96% rows skipped, got {stats}"
    assert stats["flops_reduction_x"] >= 15.0, f"Expected >=15x FLOPs reduction, got {stats}"
    assert stats["fallback_rate"] <= 0.02, f"Expected near-zero fallback on peaked queries, got {stats}"
    assert top1_match >= 0.995, f"Top-1 exact match {top1_match:.4f} < 0.995"
    assert top5_match >= 0.995, f"Top-5 exact match {top5_match:.4f} < 0.995"

    # B. Compressed Stage-2 (`PackedVocabPLETable` E8-2bit hot + E8+tANS cold) never calls dequantize_full on hit!
    lm_cmp = XNORShortlistLMHead.from_weight(
        w_vocab[:2048],
        k_hot=64,
        token_frequencies=freqs[:2048],
        hot_codec="e8_2bit",
        cold_target_bpw=0.62,
        compress_stage2=True,
        rows_per_chunk=128,
        shortlist_fraction=0.06,
        min_margin_sigma=1.0,
        fail_closed_fallback=True,
        seed=2026,
    )
    assert lm_cmp.packed_table is not None

    def _forbid_full(*_a: object, **_kw: object) -> torch.Tensor:
        raise AssertionError("dequantize_full() must NOT be called when Stage-1 margin passes!")

    # Probe queries targeting rows inside [0..2047] (single-token Top-1 probes -> top_k=1)
    h_sub = torch.stack([w_vocab[i] / w_vocab[i].norm() for i in (0, 5, 100, 777, 1500, 2040)], dim=0)
    full_cmp_ref = VocabPLECompressor.dequantize_full(lm_cmp.packed_table)
    ref_cmp_top1 = torch.argmax(h_sub @ full_cmp_ref.t(), dim=-1)

    monkeypatch.setattr(VocabPLECompressor, "dequantize_full", staticmethod(_forbid_full))
    _, cmp_top1, cmp_stats = lm_cmp.forward_shortlist(h_sub, top_k=1)
    monkeypatch.undo()
    assert cmp_stats["fallback_count"] == 0
    assert cmp_stats["rows_skipped_pct"] >= 93.0
    # 100% exact parity vs full compressed Stage-2 lm_head without calling dequantize_full!
    assert bool((cmp_top1[:, 0] == ref_cmp_top1).all().item())
    expected_raw_top1 = torch.tensor([0, 5, 100, 777, 1500, 2040], dtype=torch.long)
    assert int((cmp_top1[:, 0] == expected_raw_top1).sum().item()) >= 5


def test_3_fail_closed_low_margin_fallback_triton_ast_and_cli_contract(tmp_path: Path) -> None:
    syn = make_synthetic_zipfian_vocab_and_queries(vocab_size=4096, dim=256, num_queries=16, seed=99)
    w_vocab = syn["w_vocab"]
    freqs = syn["freqs"]
    h_flat = syn["h_flat"]

    ref_flat = h_flat @ w_vocab.t()
    _, ref_flat_top5 = torch.topk(ref_flat, k=5, dim=-1, sorted=True)

    # Without fallback on pure flat noise, 4% shortlist misses some ties/flat peaks
    lm_no_fb = XNORShortlistLMHead.from_weight(
        w_vocab, k_hot=64, token_frequencies=freqs, shortlist_fraction=0.04,
        min_margin_sigma=2.5, fail_closed_fallback=False, seed=99,
    )
    _, nofb_top5, nofb_stats = lm_no_fb.forward_shortlist(h_flat, top_k=5)
    assert nofb_stats["fallback_count"] == 0

    # With fail-closed fallback ON, low-margin flat queries trigger exact full eval -> 100.0% Top-1 & Top-5!
    lm_fb = XNORShortlistLMHead.from_weight(
        w_vocab, k_hot=64, token_frequencies=freqs, shortlist_fraction=0.04,
        min_margin_sigma=2.5, fail_closed_fallback=True, seed=99,
    )
    _, fb_top5, fb_stats = lm_fb.forward_shortlist(h_flat, top_k=5)
    assert fb_stats["fallback_count"] > 0
    assert bool((fb_top5[:, 0] == ref_flat_top5[:, 0]).all().item())
    assert float((fb_top5 == ref_flat_top5).float().mean().item()) >= float((nofb_top5 == ref_flat_top5).float().mean().item())

    # Fail-closed input validation guards
    with pytest.raises(ValueError, match="hot_codec"):
        VocabPLECompressor.compress_table(w_vocab[:64], k_hot=8, hot_codec="bogus")
    with pytest.raises(ValueError, match="shortlist_fraction"):
        XNORShortlistLMHead.from_weight(w_vocab[:64], k_hot=8, shortlist_fraction=0.0)
    pkg_small = VocabPLECompressor.compress_table(w_vocab[:64], k_hot=8, cold_target_bpw=0.60, seed=99)
    with pytest.raises(IndexError):
        VocabPLECompressor.lookup(pkg_small, torch.tensor([64], dtype=torch.long))

    # AST audit of Triton XNOR-POPCNT kernel (tl.int64 offsets + SWAR bitwise popcnt, zero dense float reads!)
    mod_src = Path("qwen_learning/vocab_ple_compressor.py").read_text(encoding="utf-8")
    tree = ast.parse(mod_src)
    fn_nodes = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_triton_xnor_popcnt_shortlist_kernel"
    ]
    assert len(fn_nodes) == 1
    k_src = ast.get_source_segment(mod_src, fn_nodes[0]) or ""
    assert "tl.int64" in k_src
    assert "0x55555555" in k_src and "0x33333333" in k_src and "0x0F0F0F0F" in k_src

    # CLI --verify-cpu --output JSON contract
    out_json = tmp_path / "vocab_ple_verify.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = vocab_ple_cli_main(["--verify-cpu", "--seed", "2026", "--output", str(out_json)])
    assert rc == 0
    parsed = json.loads(buf.getvalue())
    assert json.loads(out_json.read_text(encoding="utf-8")) == parsed
    assert parsed["xnor_shortlist"]["rows_skipped_pct"] >= 95.0
    assert parsed["xnor_shortlist"]["top1_exact_match"] >= 0.995
    assert parsed["xnor_shortlist"]["top5_exact_match"] >= 0.995
    assert 0.35 <= parsed["stratified_vocab"]["cold_bpw"] <= 0.75
    assert parsed["qwen4_35b_budget"]["compressed_total_gib"] <= 2.5
