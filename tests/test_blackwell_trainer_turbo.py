"""Tests for Wave-4 Phase 4A Blackwell Torch/CUDA Training Turbocharger (`blackwell_trainer_turbo`).

All tests run strictly on CPU (GPU-courtesy-safe while Reimann uses the RTX 5090) while
verifying exact numerical/gradient parity, pad-masking invariance, Polar-Express Muon + AdamW
hybrid scheduling, FP8 linear fallback/STE gradients, CUDAGraph wrapper contract, and CLI JSON.
"""
from __future__ import annotations

import io
from contextlib import redirect_stdout
import json
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.blackwell_trainer_turbo import (
    BatchedMultimodalVectorizer,
    BlackwellFP8Linear,
    BlackwellMuonAdamWHybrid,
    BlackwellPrecisionConfig,
    ChunkedVocabCrossEntropy,
    E8StraightThroughLinear,
    StaticCUDAGraphStep,
    TritonE8CompressedLinear,
    _BenchMiniBackbone,
    blackwell_precision_context,
    chunked_cross_entropy,
    convert_linear_to_e8_ste,
    convert_linear_to_fp8,
    convert_linear_to_triton_e8,
    detect_blackwell_turbo_capabilities,
    estimate_chunked_ce_vram,
    estimate_compressed_native_training_memory,
    is_fp8_scaled_mm_eligible,
    main as turbo_cli_main,
    masked_mean_pool,
    pack_multimodal_batch,
    pad_multimodal_batch,
    partition_parameters_for_muon_adamw,
    polar_express_orthogonalize,
    run_turbo_benchmark,
)
from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, E8LatticeLinear
from qwen_learning.unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig


def test_chunked_vocab_cross_entropy_exact_gradient_parity_and_vram_budget() -> None:
    torch.manual_seed(41)
    # 1. Exact float64 parity (loss, grad_hidden, grad_weight, grad_bias) with non-divisible chunks + ignore_index
    b_sz, t_len, d_in, vocab = 3, 19, 24, 137
    h_ref = torch.randn(b_sz, t_len, d_in, dtype=torch.float64, requires_grad=True)
    w_ref = torch.randn(vocab, d_in, dtype=torch.float64, requires_grad=True)
    b_ref = torch.randn(vocab, dtype=torch.float64, requires_grad=True)
    targets = torch.randint(0, vocab, (b_sz, t_len), dtype=torch.long)
    targets[0, :5] = -100
    targets[2, -4:] = -100

    for ls, zw, red, shift in (
        (0.0, 0.0, "mean", False),
        (0.1, 0.0, "mean", False),
        (0.0, 1e-3, "mean", True),
        (0.08, 5e-4, "sum", True),
    ):
        h1 = h_ref.detach().clone().requires_grad_(True)
        w1 = w_ref.detach().clone().requires_grad_(True)
        b1 = b_ref.detach().clone().requires_grad_(True)

        # Reference dense full-logit computation
        if shift:
            h_s = h1[:, :-1, :].reshape(-1, d_in)
            y_s = targets[:, 1:].reshape(-1)
        else:
            h_s = h1.reshape(-1, d_in)
            y_s = targets.reshape(-1)
        valid = y_s != -100
        logits_v = F.linear(h_s[valid], w1, b1)
        loss_ref = F.cross_entropy(logits_v, y_s[valid], label_smoothing=ls, reduction=red)
        if zw > 0.0:
            lse_v = torch.logsumexp(logits_v, dim=-1)
            z_term = zw * (lse_v * lse_v)
            loss_ref = loss_ref + (z_term.mean() if red == "mean" else z_term.sum())
        loss_ref.backward()

        # Chunked memory-bounded computation (chunk_size=7 does not divide active count!)
        h2 = h_ref.detach().clone().requires_grad_(True)
        w2 = w_ref.detach().clone().requires_grad_(True)
        b2 = b_ref.detach().clone().requires_grad_(True)
        loss_chk = chunked_cross_entropy(
            h2,
            w2,
            targets,
            lm_head_bias=b2,
            chunk_size=7,
            label_smoothing=ls,
            z_loss_weight=zw,
            reduction=red,
            shift_labels=shift,
        )
        loss_chk.backward()

        assert abs(float(loss_ref.item()) - float(loss_chk.item())) < 1e-12
        assert float((h1.grad - h2.grad).abs().max().item()) < 1e-12
        assert float((w1.grad - w2.grad).abs().max().item()) < 1e-12
        assert float((b1.grad - b2.grad).abs().max().item()) < 1e-12

    # 2. Frozen weight (requires_grad=False) still yields exact grad_hidden and skips grad_weight
    lm_head = nn.Linear(d_in, vocab, bias=False)
    lm_head.weight.requires_grad_(False)
    h_f = torch.randn(2, 10, d_in, dtype=torch.float32, requires_grad=True)
    y_f = torch.randint(0, vocab, (2, 10), dtype=torch.long)
    mod_ce = ChunkedVocabCrossEntropy(chunk_size=4, shift_labels=True)
    loss_m = mod_ce(h_f, lm_head, y_f)
    loss_m.backward()
    assert h_f.grad is not None and torch.isfinite(h_f.grad).all()
    assert lm_head.weight.grad is None

    # 3. Edge cases: all-ignored targets & T==1 shift_labels -> exact 0.0 with finite zero grads
    h_ign = torch.randn(2, 6, d_in, requires_grad=True)
    w_ign = torch.randn(vocab, d_in, requires_grad=True)
    y_ign = torch.full((2, 6), -100, dtype=torch.long)
    loss_ign = chunked_cross_entropy(h_ign, w_ign, y_ign, chunk_size=3, shift_labels=True)
    loss_ign.backward()
    assert float(loss_ign.item()) == 0.0
    assert float(h_ign.grad.abs().max().item()) == 0.0
    assert float(w_ign.grad.abs().max().item()) == 0.0

    h_t1 = torch.randn(2, 1, d_in, requires_grad=True)
    w_t1 = torch.randn(vocab, d_in, requires_grad=True)
    y_t1 = torch.tensor([[5], [7]], dtype=torch.long)
    loss_t1 = chunked_cross_entropy(h_t1, w_t1, y_t1, chunk_size=4, shift_labels=True)
    loss_t1.backward()
    assert float(loss_t1.item()) == 0.0
    assert float(h_t1.grad.abs().max().item()) == 0.0

    # 4. Out-of-range target fails closed
    with pytest.raises(ValueError, match="out of vocab range"):
        chunked_cross_entropy(
            torch.randn(2, d_in),
            torch.randn(vocab, d_in),
            torch.tensor([0, vocab], dtype=torch.long),
            chunk_size=2,
        )

    # 5. Analytical 151k / 248k VRAM savings (> 10x reduction!)
    est_151k = estimate_chunked_ce_vram(batch_size=12, seq_len=512, vocab_size=151_936, chunk_size=256)
    est_248k = estimate_chunked_ce_vram(batch_size=12, seq_len=512, vocab_size=248_320, chunk_size=256)
    assert est_151k["vram_reduction_x"] >= 24.0
    assert est_248k["vram_reduction_x"] >= 24.0
    assert est_248k["full_logit_peak_mib"] > 10_000.0
    assert est_248k["chunked_logit_peak_mib"] < 550.0


def test_batched_multimodal_vectorizer_exact_b1_vs_bn_parity_and_packed_mask() -> None:
    torch.manual_seed(42)
    d_model = 64
    vocab = 192
    backbone = _BenchMiniBackbone(vocab_size=vocab, d_model=d_model, n_layers=2, n_heads=4)
    cfg = UnifiedOmniConfig(
        d_model=d_model,
        image_size=32,
        patch_size=16,
        video_default_frames=4,
        audio_n_mels=16,
        audio_out_frames=8,
        music_out_frames=12,
        spatial_num_points=8,
        contrastive_dim=32,
        zimage_cond_dim=64,
        meta_queries=4,
    )
    omni = UnifiedOmniBrainModel(backbone, cfg=cfg)
    omni.eval()

    # Build 4 multimodal items with HETEROGENEOUS sequence lengths
    lengths = [11, 17, 9, 21]
    items = []
    for idx, seq_l in enumerate(lengths):
        ids = torch.randint(1, vocab, (seq_l,), dtype=torch.long)
        lbl = ids.clone()
        lbl[:4] = -100
        harm = F.softmax(torch.randn(2, 12), dim=-1)
        items.append({
            "input_ids": ids,
            "labels": lbl,
            "rgb": torch.rand(3, cfg.image_size, cfg.image_size),
            "video": torch.rand(cfg.video_default_frames, 3, cfg.image_size, cfg.image_size),
            "video_motion": 0.35 + 0.1 * idx,
            "mel": torch.randn(cfg.audio_out_frames, cfg.audio_n_mels) * 0.5,
            "music_mel": torch.randn(cfg.music_out_frames, cfg.audio_n_mels) * 0.5,
            "music_harm": harm,
            "music_bpm": 100.0 + 10.0 * idx,
            "geo": torch.randn(cfg.spatial_num_points, 6),
            "lobe_idx": idx % cfg.num_lobes,
            "arm_idx": idx % cfg.num_arms,
            "ctrl": [0.5, 0.4, 0.6, 0.5],
        })

    # Reference: serial B=1 forward passes through omni.forward_omni
    with torch.no_grad():
        serial_pools = []
        serial_embeds = []
        serial_lobe_logits = []
        serial_rgb = []
        serial_lm_losses = []
        for it in items:
            out_s = omni.forward_omni(
                input_ids=it["input_ids"].unsqueeze(0),
                rgb_images=it["rgb"].unsqueeze(0),
                audio_mel=it["mel"].unsqueeze(0),
                spatial_3d=it["geo"].unsqueeze(0),
                labels=it["labels"].unsqueeze(0),
                decode_modalities=True,
            )
            serial_pools.append(out_s["pooled_hidden"])
            serial_embeds.append(out_s["joint_embed"])
            serial_lobe_logits.append(out_s["route"]["lobe_logits"])
            serial_rgb.append(out_s["native_rgb_64x64"])
            serial_lm_losses.append(float(out_s["lm_loss"].item()))

        ref_pool = torch.cat(serial_pools, dim=0)
        ref_emb = torch.cat(serial_embeds, dim=0)
        ref_lobe = torch.cat(serial_lobe_logits, dim=0)
        ref_rgb = torch.cat(serial_rgb, dim=0)
        ref_lm_mean = sum(serial_lm_losses) / len(serial_lm_losses)

        # Batched: ONE single B=4 forward pass with exact masked pooling & chunked CE!
        batch = pad_multimodal_batch(items, pad_token_id=0)
        out_b = BatchedMultimodalVectorizer.forward_omni_batched(
            omni,
            batch,
            decode_modalities=True,
            use_chunked_ce=True,
            ce_chunk_size=16,
            lm_loss_mode="per_sample",
        )

    assert float((out_b["pooled_hidden"] - ref_pool).abs().max().item()) < 1e-5
    assert float((out_b["joint_embed"] - ref_emb).abs().max().item()) < 1e-5
    assert float((out_b["route"]["lobe_logits"] - ref_lobe).abs().max().item()) < 1e-5
    assert float((out_b["native_rgb_64x64"] - ref_rgb).abs().max().item()) < 1e-5
    assert abs(float(out_b["lm_loss"].item()) - ref_lm_mean) < 1e-5

    # End-to-end vectorized joint step backward populates finite cortical gradients
    omni.train()
    omni.backbone.requires_grad_(False)
    total_loss, metrics = BatchedMultimodalVectorizer.vectorized_joint_loss(
        omni, items, pad_token_id=0, use_chunked_ce=True, ce_chunk_size=16, run_cycle=True
    )
    assert torch.isfinite(total_loss) and metrics["batch_size"] == 4.0
    total_loss.backward()
    grad_norms = [
        float(p.grad.norm().item())
        for n, p in omni.named_parameters()
        if not n.startswith("backbone.") and p.grad is not None
    ]
    assert len(grad_norms) >= 10 and all(math.isfinite(g) for g in grad_norms)

    # Packed zero-padding batch: exact cu_seqlens, reset position_ids, cross-sample -100, block-causal mask
    packed = pack_multimodal_batch(items)
    assert packed.cu_seqlens.tolist() == [0, 11, 28, 37, 58]
    assert packed.max_seqlen == 21
    assert packed.position_ids[0, :11].tolist() == list(range(11))
    assert packed.position_ids[0, 11:28].tolist() == list(range(17))
    assert packed.labels is not None
    for boundary in (0, 11, 28, 37):
        assert int(packed.labels[0, boundary].item()) == -100
    # Verify block-causal isolation: sample 1 token 11 CANNOT attend to sample 0 token 10!
    m = packed.block_causal_mask[0, 0]
    assert float(m[11, 10].item()) == float("-inf")
    assert float(m[11, 11].item()) == 0.0
    assert float(m[12, 11].item()) == 0.0
    assert float(m[11, 12].item()) == float("-inf")

    # Sanity check masked_mean_pool directly
    h_toy = torch.tensor([[[10.0, 20.0], [30.0, 40.0], [9999.0, -9999.0]]])
    m_toy = torch.tensor([[1, 1, 0]])
    pooled = masked_mean_pool(h_toy, m_toy)
    assert torch.allclose(pooled, torch.tensor([[20.0, 30.0]]))


def test_polar_express_muon_adamw_hybrid_orthogonality_scheduler_and_state_savings() -> None:
    torch.manual_seed(43)
    # 1. Polar-Express orthogonalization parity vs exact SVD polar factor U @ V^T
    for shape in ((64, 64), (128, 32), (32, 128)):
        g = torch.randn(*shape)
        u, _, vh = torch.linalg.svd(g, full_matrices=False)
        ref = u @ vh
        orth = polar_express_orthogonalize(g, steps=5)
        cos = float(F.cosine_similarity(orth.reshape(-1), ref.reshape(-1), dim=0).item())
        assert cos > 0.99, f"Expected Polar-Express cosine > 0.99 for {shape}, got {cos}"
        assert orth.shape == shape and torch.isfinite(orth).all()

    # Zero-gradient matrix stays finite zero (no NaN)
    z_orth = polar_express_orthogonalize(torch.zeros(32, 32), steps=5)
    assert torch.isfinite(z_orth).all() and float(z_orth.abs().max().item()) == 0.0

    # 2. Parameter partitioning & hybrid optimization with CosineAnnealingLR + state_dict round-trip
    model = _BenchMiniBackbone(vocab_size=128, d_model=64, n_layers=2, n_heads=4)
    m_p, a_p, counts = partition_parameters_for_muon_adamw(model)
    assert counts["muon_tensors"] > 0 and counts["adamw_tensors"] > 0
    # Verify embeddings and lm_head are strictly in AdamW, never Muon
    muon_ids = {id(p) for p in m_p}
    assert id(model.embed_tokens.weight) not in muon_ids
    assert id(model.lm_head.weight) not in muon_ids

    opt = BlackwellMuonAdamWHybrid.from_module(model, muon_lr=1e-2, adamw_lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-4)
    summary = opt.optimizer_summary()
    assert summary["muon_params"] == counts["muon_elements"]
    assert summary["adamw_params"] == counts["adamw_elements"]
    assert summary["state_memory_savings_pct"] > 0.0
    assert summary["adamw_fused_active"] is False  # CPU safely uses fused=False

    ids = torch.randint(0, 128, (2, 16))
    losses = []
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        out = model(inputs_embeds=model.embed_tokens(ids), labels=ids)
        loss = out["loss"]
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach().item()))
    assert losses[-1] < losses[0], f"Expected hybrid Muon+AdamW to reduce loss, got {losses[0]} -> {losses[-1]}"

    # Verify CosineAnnealingLR propagated into inner AdamW group as well
    assert opt._inner_adamw is not None
    assert opt._inner_adamw.param_groups[0]["lr"] < 2e-3

    # State dict round-trip
    sd = opt.state_dict()
    opt.load_state_dict(sd)


def test_blackwell_fp8_linear_conversion_fallback_and_simulated_ste_gradients() -> None:
    torch.manual_seed(44)
    # 1. Exact CPU fallback parity vs nn.Linear (forward + backward)
    base = nn.Linear(64, 48, bias=True)
    fp8 = BlackwellFP8Linear.from_linear(base, simulate_fp8_on_cpu=False)
    x_ref = torch.randn(2, 16, 64, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    assert is_fp8_scaled_mm_eligible(x_fp8.reshape(-1, 64), fp8.weight) is False

    y_ref = base(x_ref)
    y_fp8 = fp8(x_fp8)
    y_ref.sum().backward()
    y_fp8.sum().backward()
    assert fp8.fallback_calls == 1 and fp8.fp8_hw_calls == 0
    assert float((y_ref - y_fp8).abs().max().item()) < 1e-6
    assert float((x_ref.grad - x_fp8.grad).abs().max().item()) < 1e-6
    assert float((base.weight.grad - fp8.weight.grad).abs().max().item()) < 1e-5
    assert float((base.bias.grad - fp8.bias.grad).abs().max().item()) < 1e-5

    # 2. Simulated FP8 E4M3 forward + finite STE backward + all-zero safety
    fp8_sim = BlackwellFP8Linear.from_linear(base, simulate_fp8_on_cpu=True)
    x_s = x_ref.detach().clone().requires_grad_(True)
    y_s = fp8_sim(x_s)
    cos = float(F.cosine_similarity(y_ref.detach().reshape(-1), y_s.detach().reshape(-1), dim=0).item())
    assert cos > 0.995
    y_s.pow(2).mean().backward()
    assert x_s.grad is not None and torch.isfinite(x_s.grad).all()
    assert fp8_sim.weight.grad is not None and torch.isfinite(fp8_sim.weight.grad).all()

    y_zero = fp8_sim(torch.zeros(4, 64))
    assert torch.isfinite(y_zero).all()

    # 3. Module conversion respects exclusions and 16-alignment
    net = nn.Sequential()
    net.add_module("embed_proj", nn.Linear(64, 64))
    net.add_module("hidden_ok", nn.Linear(64, 128))
    net.add_module("unaligned", nn.Linear(64, 70))
    net.add_module("lm_head", nn.Linear(128, 256))
    n_conv = convert_linear_to_fp8(net, min_dim=64, exclude_names=("lm_head", "embed"))
    assert n_conv == 1
    assert isinstance(net.hidden_ok, BlackwellFP8Linear)
    assert not isinstance(net.embed_proj, BlackwellFP8Linear)
    assert not isinstance(net.unaligned, BlackwellFP8Linear)
    assert not isinstance(net.lm_head, BlackwellFP8Linear)


def test_precision_context_static_cuda_graph_fallback_and_cpu_bench_cli() -> None:
    # 1. Capabilities & precision context on CPU
    caps = detect_blackwell_turbo_capabilities()
    assert "torch_version" in caps and "fp8_scaled_mm_hw" in caps
    with blackwell_precision_context("cpu", BlackwellPrecisionConfig(use_bf16=True, cpu_bf16_autocast=False)) as info:
        assert info["device_type"] == "cpu" and info["autocast_enabled"] is False
    with blackwell_precision_context("cpu", BlackwellPrecisionConfig(use_bf16=True, cpu_bf16_autocast=True)) as info2:
        assert info2["autocast_enabled"] is True and info2["autocast_dtype"] == "bfloat16"

    # 2. StaticCUDAGraphStep CPU eager fallback & strict signature checks
    lin = nn.Linear(16, 8)
    wrapped = StaticCUDAGraphStep(lambda t: lin(t).relu(), warmup_steps=2, fallback_on_shape_mismatch=True)
    x1 = torch.randn(4, 16)
    y1 = wrapped(x1)
    assert wrapped.mode == "eager_cpu_fallback"
    assert wrapped.eager_fallback_count == 1
    assert torch.allclose(y1, lin(x1).relu())
    # Shape change gracefully falls back when fallback_on_shape_mismatch=True
    x2 = torch.randn(6, 16)
    y2 = wrapped(x2)
    assert y2.shape == (6, 8) and wrapped.eager_fallback_count == 2

    strict_wrap = StaticCUDAGraphStep(lambda t: lin(t), fallback_on_shape_mismatch=False)
    strict_wrap.capture(x1)
    with pytest.raises(ValueError, match="signature mismatch"):
        strict_wrap(x2)

    # 3. CPU benchmark harness & CLI JSON contract (never launches CUDA)
    rep = run_turbo_benchmark(
        device="cpu", batch_size=4, seq_len=24, d_model=64, n_layers=1, vocab_size=256, ce_chunk_size=32, steps=2
    )
    assert rep["baseline_serial_b1_fp32"]["tok_per_s"] > 0.0
    assert rep["turbo_batched_blackwell"]["tok_per_s"] > 0.0
    assert rep["speedup_x"] > 0.0
    assert rep["analytical_248k_ce_vram"]["vram_reduction_x"] >= 24.0

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = turbo_cli_main([
            "--bench-cpu",
            "--batch-size", "4",
            "--seq-len", "24",
            "--d-model", "64",
            "--n-layers", "1",
            "--vocab-size", "256",
            "--ce-chunk-size", "32",
            "--steps", "2",
        ])
    assert rc == 0
    parsed = json.loads(buf.getvalue())
    assert parsed["device"] == "cpu" and parsed["turbo_batched_blackwell"]["tok_per_s"] > 0.0


def test_chunked_ce_dispatches_to_triton_when_eligible_and_liger_pytorch_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qwen_learning.blackwell_triton_train_kernels as triton_train

    torch.manual_seed(530)
    b_sz, t_len, d_in, vocab = 2, 15, 24, 131
    h0 = torch.randn(b_sz, t_len, d_in, dtype=torch.float64)
    w0 = torch.randn(vocab, d_in, dtype=torch.float64) * 0.2
    b0 = torch.randn(vocab, dtype=torch.float64) * 0.1
    targets = torch.randint(0, vocab, (b_sz, t_len), dtype=torch.long)
    targets[0, :3] = -100
    targets[1, -2:] = -100

    # 1. Exact float64 parity (< 1e-12) between backend='liger_pytorch' and backend='pytorch'
    h1, w1, b1 = [t.detach().clone().requires_grad_(True) for t in (h0, w0, b0)]
    loss_py = chunked_cross_entropy(
        h1,
        w1,
        targets,
        lm_head_bias=b1,
        chunk_size=7,
        label_smoothing=0.05,
        z_loss_weight=1e-3,
        shift_labels=True,
        backend="pytorch",
    )
    loss_py.backward()

    h2, w2, b2 = [t.detach().clone().requires_grad_(True) for t in (h0, w0, b0)]
    loss_lg = chunked_cross_entropy(
        h2,
        w2,
        targets,
        lm_head_bias=b2,
        chunk_size=7,
        vocab_tile_size=29,
        label_smoothing=0.05,
        z_loss_weight=1e-3,
        shift_labels=True,
        backend="liger_pytorch",
    )
    loss_lg.backward()

    assert abs(float(loss_py.item()) - float(loss_lg.item())) < 1e-12
    assert float((h1.grad - h2.grad).abs().max().item()) < 1e-12
    assert float((w1.grad - w2.grad).abs().max().item()) < 1e-12
    assert float((b1.grad - b2.grad).abs().max().item()) < 1e-12

    # 2. Invalid backend fails closed
    with pytest.raises(ValueError, match="Unsupported backend"):
        chunked_cross_entropy(h0.float(), w0.float(), targets, shift_labels=True, backend="bogus")

    # 3. Auto-dispatch spy: eligible tensors route to triton_chunked_vocab_ce when prefer_triton=True
    orig_triton_ce = triton_train.triton_chunked_vocab_ce
    calls: list[dict[str, object]] = []

    def _spy_triton_ce(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append({"backend": kwargs.get("backend"), "vocab_tile_size": kwargs.get("vocab_tile_size")})
        fwd_kwargs = dict(kwargs)
        fwd_kwargs["backend"] = "pytorch"
        return orig_triton_ce(*args, **fwd_kwargs)

    monkeypatch.setattr(triton_train, "is_triton_ce_eligible", lambda _h: True)
    monkeypatch.setattr(triton_train, "triton_chunked_vocab_ce", _spy_triton_ce)

    hf = h0.float().detach().clone().requires_grad_(True)
    wf = w0.float().detach().clone().requires_grad_(True)
    bf = b0.float().detach().clone().requires_grad_(True)
    loss_auto = chunked_cross_entropy(
        hf, wf, targets, lm_head_bias=bf, chunk_size=7, vocab_tile_size=32, shift_labels=True, prefer_triton=True
    )
    loss_auto.backward()
    assert len(calls) == 1
    assert calls[0]["backend"] == "auto" and calls[0]["vocab_tile_size"] == 32

    lm_mod = nn.Linear(d_in, vocab, bias=True)
    with torch.no_grad():
        lm_mod.weight.copy_(w0.float())
        lm_mod.bias.copy_(b0.float())
    ce_mod = ChunkedVocabCrossEntropy(chunk_size=7, vocab_tile_size=32, shift_labels=True, prefer_triton=True)
    loss_mod = ce_mod(h0.float(), lm_mod, targets)
    assert len(calls) == 2
    assert abs(float(loss_mod.item()) - float(loss_auto.item())) < 1e-5

    # prefer_triton=False stays on _ChunkedVocabCEFunction without calling triton_chunked_vocab_ce
    loss_no_triton = chunked_cross_entropy(
        h0.float(), w0.float(), targets, lm_head_bias=b0.float(), chunk_size=7, shift_labels=True, prefer_triton=False
    )
    assert len(calls) == 2
    assert abs(float(loss_no_triton.item()) - float(loss_auto.item())) < 1e-5


def test_e8_straight_through_linear_qat_so8_cayley_and_export() -> None:
    torch.manual_seed(531)

    # 1. Step-0 exact identity when enable_e8_ste=False (R_8 == I_8, Cayley R == I_D) & clean state_dict
    base = nn.Linear(32, 24, bias=True)
    qat_id = E8StraightThroughLinear.from_linear(
        base, cayley_rank=4, use_local_so8=True, enable_e8_ste=False, train_base_weight=True
    )
    x = torch.randn(4, 6, 32)
    r8_0 = qat_id.local_so8_matrix()
    assert float((r8_0 - torch.eye(8)).abs().max().item()) < 1e-6
    assert abs(float(torch.linalg.det(r8_0).item()) - 1.0) < 1e-5
    assert qat_id.cayley is not None
    rc_0 = qat_id.cayley.rotation_matrix()
    assert float((rc_0 - torch.eye(24)).abs().max().item()) < 1e-6
    assert float((qat_id(x) - base(x)).abs().max().item()) < 1e-6

    sd = qat_id.state_dict()
    assert sum(1 for k in sd if k.endswith(".weight")) == 1
    qat_id.load_state_dict(sd)

    # 2. Active E8 STE QAT across divisible (32->24) and non-multiple-of-8 (29->20) shapes + BF16 autocast
    for in_f, out_f in ((32, 24), (29, 20)):
        lin = nn.Linear(in_f, out_f, bias=True)
        qat = E8StraightThroughLinear.from_linear(
            lin, cayley_rank=4, use_local_so8=True, enable_e8_ste=True, train_base_weight=True
        )
        xin = torch.randn(8, in_f)
        target = torch.randn(8, out_f)

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            y_bf16 = qat(xin)
            loss_bf16 = F.mse_loss(y_bf16.float(), target)
        loss_bf16.backward()

        assert qat.base.weight.grad is not None and float(qat.base.weight.grad.abs().max().item()) > 0.0
        assert qat.so8_raw is not None and qat.so8_raw.grad is not None
        assert torch.isfinite(qat.so8_raw.grad).all() and float(qat.so8_raw.grad.abs().max().item()) > 0.0
        assert qat.cayley is not None and qat.cayley.v_param.grad is not None
        assert torch.isfinite(qat.cayley.v_param.grad).all() and float(qat.cayley.v_param.grad.abs().max().item()) > 0.0

        # Train 8 Adam steps and verify loss decreases while preserving exact SO(8) & SO(D) orthogonality
        opt = torch.optim.Adam(qat.parameters(), lr=3e-2)
        losses: list[float] = []
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            loss_step = F.mse_loss(qat(xin), target)
            loss_step.backward()
            opt.step()
            losses.append(float(loss_step.detach().item()))
        assert losses[-1] < losses[0], f"Expected E8 QAT loss drop for ({in_f}, {out_f}), got {losses[0]} -> {losses[-1]}"

        metrics = qat.e8_quantization_metrics()
        assert metrics["so8_orthogonality_err"] < 1e-5
        assert metrics["cayley_orthogonality_err"] < 1e-5
        assert metrics["e8_ste_cosine"] > 0.90

        # Export merged Cayley + weight into packed E8LatticeLinear
        exported = qat.merge_adapters_and_export_e8(mode="e8_2bit", tower_rank=2)
        assert isinstance(exported, E8LatticeLinear)
        with torch.no_grad():
            y_qat = qat(xin)
            y_exp = exported(xin)
        assert y_exp.shape == (8, out_f) and torch.isfinite(y_exp).all()
        cos_exp = float(F.cosine_similarity(y_qat.reshape(-1), y_exp.reshape(-1), dim=0).item())
        assert cos_exp > 0.95

    # 3. convert_linear_to_e8_ste respects min_dim, exclusions, and idempotency
    net = nn.Sequential()
    net.add_module("embed_proj", nn.Linear(64, 64))
    net.add_module("hidden_ok", nn.Linear(64, 48))
    net.add_module("tiny_skip", nn.Linear(16, 48))
    net.add_module("lm_head", nn.Linear(48, 128))
    n1 = convert_linear_to_e8_ste(net, min_dim=32, exclude_names=("lm_head", "embed"), cayley_rank=4)
    assert n1 == 1
    assert isinstance(net.hidden_ok, E8StraightThroughLinear)
    assert not isinstance(net.embed_proj, E8StraightThroughLinear)
    assert not isinstance(net.tiny_skip, E8StraightThroughLinear)
    assert not isinstance(net.lm_head, E8StraightThroughLinear)
    assert convert_linear_to_e8_ste(net, min_dim=32, exclude_names=("lm_head", "embed"), cayley_rank=4) == 0


def test_triton_e8_compressed_linear_zero_dense_training_with_muon_and_liger_ce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(542)

    # 1. Step-0 exact preservation vs E8LatticeLinear & ZERO dense (M, N) weight buffers/params!
    base = nn.Linear(64, 48, bias=True)
    pkg = ActivationWeightedE8Compressor.compress(base.weight.detach(), mode="e8_2bit", tower_rank=0, seed=2026)
    e8_ref = E8LatticeLinear(pkg, bias=base.bias)
    comp = TritonE8CompressedLinear.from_packed_e8(
        pkg,
        bias=base.bias,
        tower_rank=4,
        cayley_rank=4,
        use_local_so8=True,
        apply_rmsnorm=False,
    )
    x_probe = torch.randn(4, 64)
    with torch.no_grad():
        y_ref = e8_ref(x_probe)
        y_step0 = comp(x_probe)
    assert float((y_step0 - y_ref).abs().max().item()) < 1e-5

    # Confirm ZERO dense (M, N) float parameter or buffer exists anywhere inside TritonE8CompressedLinear!
    for p_name, p in comp.named_parameters():
        assert p.numel() < 64 * 48, f"Dense weight parameter leaked in {p_name}: {tuple(p.shape)}"
    mem = comp.memory_footprint_summary()
    assert mem["frozen_e8_bytes"] < mem["dense_bf16_weight_bytes"] * 0.25
    assert mem["training_ram_savings_x"] > 2.0

    # 2. Forbid ActivationWeightedE8Compressor.dequantize during ALL forward/backward/training steps!
    def _forbid_dequant(*_a: object, **_kw: object) -> torch.Tensor:
        raise AssertionError("Dense dequantize() must NEVER be called during compressed-native training!")

    monkeypatch.setattr(ActivationWeightedE8Compressor, "dequantize", classmethod(_forbid_dequant))

    # Non-multiple-of-8 width + fused RMSNorm + BF16 autocast: all adapters get exact finite non-zero grads!
    lin_odd = nn.Linear(29, 20, bias=True)
    comp_odd = TritonE8CompressedLinear.from_linear(
        lin_odd,
        mode="e8_1p6bit",
        tower_rank=4,
        cayley_rank=4,
        use_local_so8=True,
        apply_rmsnorm=True,
    )
    x_odd = torch.randn(6, 29, requires_grad=True)
    t_odd = torch.randn(6, 20)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        y_odd = comp_odd(x_odd)
        loss_odd = F.mse_loss(y_odd.float(), t_odd)
    loss_odd.backward()
    assert x_odd.grad is not None and torch.isfinite(x_odd.grad).all() and float(x_odd.grad.abs().max().item()) > 0.0
    assert comp_odd.u_tower is not None and comp_odd.u_tower.grad is not None and float(comp_odd.u_tower.grad.abs().max().item()) > 0.0
    assert comp_odd.so8_raw is not None and comp_odd.so8_raw.grad is not None and float(comp_odd.so8_raw.grad.abs().max().item()) > 0.0
    assert comp_odd.cayley_rotor is not None and comp_odd.cayley_rotor.v_param.grad is not None
    assert float(comp_odd.cayley_rotor.v_param.grad.abs().max().item()) > 0.0
    assert comp_odd.norm_weight is not None and comp_odd.norm_weight.grad is not None and float(comp_odd.norm_weight.grad.abs().max().item()) > 0.0
    assert comp_odd.bias is not None and comp_odd.bias.grad is not None and float(comp_odd.bias.grad.abs().max().item()) > 0.0

    # 3. End-to-End Compressed-Native LM Training: convert_linear_to_triton_e8 + BlackwellMuonAdamWHybrid + Liger CE!
    lm = _BenchMiniBackbone(vocab_size=128, d_model=64, n_layers=2, n_heads=4)
    n_conv = convert_linear_to_triton_e8(
        lm,
        min_dim=32,
        exclude_names=("lm_head", "embed"),
        mode="e8_2bit",
        tower_rank=4,
        cayley_rank=4,
        use_local_so8=True,
    )
    assert n_conv == 8  # 2 layers x (qkv, proj, mlp_up, mlp_dn)
    assert not isinstance(lm.lm_head, TritonE8CompressedLinear)
    assert convert_linear_to_triton_e8(lm, min_dim=32, exclude_names=("lm_head", "embed")) == 0

    opt = BlackwellMuonAdamWHybrid.from_module(lm, muon_lr=2e-2, adamw_lr=5e-3)
    ids = torch.randint(0, 128, (2, 16))
    losses: list[float] = []
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        out = lm(inputs_embeds=lm.embed_tokens(ids), labels=None)
        loss = chunked_cross_entropy(
            out["hidden_states"],
            lm.lm_head.weight,
            ids,
            chunk_size=8,
            vocab_tile_size=32,
            shift_labels=True,
            backend="liger_pytorch",
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    assert losses[-1] < losses[0], f"Expected compressed-native training loss drop, got {losses[0]} -> {losses[-1]}"

    # Verify orthogonality & state_dict round-trip across every converted TritonE8CompressedLinear
    for mod in lm.modules():
        if isinstance(mod, TritonE8CompressedLinear):
            om = mod.orthogonality_metrics()
            assert om["so8_orthogonality_err"] < 1e-5
            assert om["cayley_orthogonality_err"] < 1e-5
    sd = lm.state_dict()
    lm.load_state_dict(sd)

    # 4. Offline merge_and_recompress_e8 export (after lifting dequantize guard)
    monkeypatch.undo()
    exported = comp.merge_and_recompress_e8(mode="e8_2bit", tower_rank=4)
    assert isinstance(exported, E8LatticeLinear)
    with torch.no_grad():
        cos_exp = float(F.cosine_similarity(comp(x_probe).reshape(-1), exported(x_probe).reshape(-1), dim=0).item())
    assert cos_exp > 0.90

    # 5. Honest Qwen4-35B-A3B compressed-native training RAM budget (~100+ GiB -> ~18-22 GiB, fits RTX 5090!)
    ram = estimate_compressed_native_training_memory(
        total_params_b=35.0,
        unquantized_params_b=1.5,
        e8_bits_per_weight=2.04,
        trainable_adapter_params_b=0.60,
        batch_size=12,
        seq_len=512,
        vocab_size=248_320,
        ce_chunk_size=128,
    )
    assert 15.0 <= ram["total_compressed_native_gib"] <= 24.0
    assert ram["dense_bf16_baseline_gib"] >= 90.0
    assert ram["ram_reduction_x"] >= 4.0
    assert ram["fits_rtx_5090_32gb"] is True
    assert ram["spark_128gb_headroom_gib"] >= 95.0
