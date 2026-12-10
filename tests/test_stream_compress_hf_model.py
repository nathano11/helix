"""Wave 5 Sprint 2 tests: Production Streaming Shard-by-Shard `.safetensors` MoE Compressor CLI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from qwen_learning.adaptive_moe_efficiency import (
    CompressedMoELayer,
    CompressionGateError,
    EntropyAdaptiveMoERouter,
    _cosine_flat,
)
from qwen_learning.cross_expert_motif_compressor import make_synthetic_correlated_moe_layer
from qwen_learning.leech24_tans_codec import (
    decode_leech24_points_from_tans,
    is_valid_leech24_point,
)
from scripts import stream_compress_hf_model as scm


def _make_sharded_per_expert_hf_checkpoint(
    model_dir: Path,
    *,
    n_moe_layers: int = 2,
    include_dense_prefix: bool = True,
    e_cnt: int = 24,
    d_model: int = 64,
    h_inter: int = 128,
    vocab_size: int = 128,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build a realistic multi-shard HF BF16 MoE checkpoint on disk."""
    model_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    total_layers = n_moe_layers + (1 if include_dense_prefix else 0)

    cfg = {
        "_name_or_path": r"C:\Users\natha\local_cache\SecretHostPath\MockMoE",
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": total_layers,
        "hidden_size": d_model,
        "intermediate_size": h_inter,
        "moe_intermediate_size": h_inter,
        "num_experts": e_cnt,
        "num_experts_per_tok": 8,
        "vocab_size": vocab_size,
        "first_k_dense_replace": 1 if include_dense_prefix else 0,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer"}) + "\n", encoding="utf-8",
    )

    shards: dict[str, dict[str, torch.Tensor]] = {
        "model-00001-of-00003.safetensors": {},
        "model-00002-of-00003.safetensors": {},
        "model-00003-of-00003.safetensors": {},
    }
    shard_names = list(shards.keys())
    layer_refs: dict[int, dict[str, torch.Tensor]] = {}

    # Global tensors spread across shards
    shards[shard_names[0]]["model.embed_tokens.weight"] = (
        torch.randn((vocab_size, 12), generator=g) @ torch.randn((12, d_model), generator=g) * 0.1
    ).to(torch.bfloat16)
    shards[shard_names[2]]["model.norm.weight"] = torch.ones((d_model,), dtype=torch.bfloat16)
    shards[shard_names[2]]["lm_head.weight"] = (
        torch.randn((vocab_size, 12), generator=g) @ torch.randn((12, d_model), generator=g) * 0.1
    ).to(torch.bfloat16)

    for l_idx in range(total_layers):
        prefix = f"model.layers.{l_idx}"
        target_shard = shard_names[l_idx % len(shard_names)]
        q_proj = (
            torch.randn((d_model, 12), generator=g) @ torch.randn((12, d_model), generator=g) * 0.12
            + torch.randn((d_model, d_model), generator=g) * 0.015
        ).to(torch.bfloat16)
        shards[target_shard][f"{prefix}.self_attn.q_proj.weight"] = q_proj
        shards[target_shard][f"{prefix}.input_layernorm.weight"] = torch.ones((d_model,), dtype=torch.bfloat16)

        if include_dense_prefix and l_idx == 0:
            # Dense-prefix MLP layer
            for name, shape in (
                ("mlp.gate_proj.weight", (h_inter, d_model)),
                ("mlp.up_proj.weight", (h_inter, d_model)),
                ("mlp.down_proj.weight", (d_model, h_inter)),
            ):
                w_d = (
                    torch.randn((shape[0], 12), generator=g) @ torch.randn((12, shape[1]), generator=g) * 0.1
                    + torch.randn(shape, generator=g) * 0.01
                ).to(torch.bfloat16)
                shards[target_shard][f"{prefix}.{name}"] = w_d
            continue

        # MoE layer with shared-basis structure across experts + scalar shared_expert_gate (1, D)
        router_gate = (torch.randn((e_cnt, d_model), generator=g) * 0.3).to(torch.bfloat16)
        shards[target_shard][f"{prefix}.mlp.gate.weight"] = router_gate
        shards[target_shard][f"{prefix}.mlp.shared_expert_gate.weight"] = torch.ones((1, d_model), dtype=torch.bfloat16)

        base_up = torch.randn((h_inter, d_model), generator=g) * 0.08
        base_gt = torch.randn((h_inter, d_model), generator=g) * 0.08
        base_dn = torch.randn((d_model, h_inter), generator=g) * 0.08
        u_e, _ = torch.linalg.qr(torch.randn((h_inter, 8), generator=g))
        v_e, _ = torch.linalg.qr(torch.randn((d_model, 8), generator=g))

        ups, gts, dns = [], [], []
        for eid in range(e_cnt):
            # Spread experts across multiple shards to prove cross-shard layer streaming!
            e_shard = shard_names[(l_idx + eid) % len(shard_names)]
            w_up = (
                base_up
                + (u_e * (torch.randn((8,), generator=g) * 0.25).unsqueeze(0)) @ v_e.T
                + torch.randn((h_inter, d_model), generator=g) * 0.012
            ).to(torch.bfloat16)
            w_gt = (
                base_gt
                + (u_e * (torch.randn((8,), generator=g) * 0.25).unsqueeze(0)) @ v_e.T
                + torch.randn((h_inter, d_model), generator=g) * 0.012
            ).to(torch.bfloat16)
            w_dn = (
                base_dn
                + (v_e * (torch.randn((8,), generator=g) * 0.25).unsqueeze(0)) @ u_e.T
                + torch.randn((d_model, h_inter), generator=g) * 0.012
            ).to(torch.bfloat16)
            shards[e_shard][f"{prefix}.mlp.experts.{eid}.up_proj.weight"] = w_up
            shards[e_shard][f"{prefix}.mlp.experts.{eid}.gate_proj.weight"] = w_gt
            shards[e_shard][f"{prefix}.mlp.experts.{eid}.down_proj.weight"] = w_dn
            ups.append(w_up)
            gts.append(w_gt)
            dns.append(w_dn)

        layer_refs[l_idx] = {
            "router_gate": router_gate,
            "experts_up": torch.stack(ups),
            "experts_gate": torch.stack(gts),
            "experts_down": torch.stack(dns),
        }

    weight_map: dict[str, str] = {}
    total_size = 0
    for sname, td in shards.items():
        sp = model_dir / sname
        save_file(td, str(sp))
        total_size += int(sp.stat().st_size)
        for k in td:
            weight_map[k] = sname

    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"config": cfg, "layer_refs": layer_refs}


def _make_single_file_fused_3d_checkpoint(
    model_dir: Path,
    *,
    e_cnt: int = 16,
    d_model: int = 64,
    h_inter: int = 128,
    seed: int = 777,
) -> dict[str, Any]:
    """Build a Qwen4/Llama-4 style single-file checkpoint with fused 3D expert banks & nested text_config."""
    model_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)

    cfg = {
        "model_type": "qwen4_omni",
        "architectures": ["Qwen4OmniForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe",
            "num_hidden_layers": 1,
            "hidden_size": d_model,
            "moe_intermediate_size": h_inter,
            "num_experts": e_cnt,
            "num_experts_per_tok": 4,
            "vocab_size": 64,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    prefix = "model.language_model.layers.0"
    router_gate = (torch.randn((e_cnt, d_model), generator=g) * 0.3).to(torch.bfloat16)
    base_up = torch.randn((h_inter, d_model), generator=g) * 0.08
    base_gt = torch.randn((h_inter, d_model), generator=g) * 0.08
    base_dn = torch.randn((d_model, h_inter), generator=g) * 0.08
    u_e, _ = torch.linalg.qr(torch.randn((h_inter, 6), generator=g))
    v_e, _ = torch.linalg.qr(torch.randn((d_model, 6), generator=g))

    gate_up_list, down_transposed_list = [], []
    for _ in range(e_cnt):
        w_gt = (base_gt + (u_e * (torch.randn((6,), generator=g) * 0.25).unsqueeze(0)) @ v_e.T + torch.randn((h_inter, d_model), generator=g) * 0.01).to(torch.bfloat16)
        w_up = (base_up + (u_e * (torch.randn((6,), generator=g) * 0.25).unsqueeze(0)) @ v_e.T + torch.randn((h_inter, d_model), generator=g) * 0.01).to(torch.bfloat16)
        w_dn = (base_dn + (v_e * (torch.randn((6,), generator=g) * 0.25).unsqueeze(0)) @ u_e.T + torch.randn((d_model, h_inter), generator=g) * 0.01).to(torch.bfloat16)
        gate_up_list.append(torch.cat((w_gt, w_up), dim=0))  # (2*H, D)
        down_transposed_list.append(w_dn.T.contiguous())     # (H, D) transposed layout!

    tensors = {
        "model.language_model.embed_tokens.weight": torch.randn((64, d_model), generator=g).to(torch.bfloat16) * 0.05,
        f"{prefix}.mlp.gate.weight": router_gate,
        f"{prefix}.mlp.experts.gate_up_proj": torch.stack(gate_up_list),      # (E, 2*H, D)
        f"{prefix}.mlp.experts.down_proj": torch.stack(down_transposed_list), # (E, H, D)
        f"{prefix}.input_layernorm.weight": torch.ones((d_model,), dtype=torch.bfloat16),
    }
    save_file(tensors, str(model_dir / "model.safetensors"))
    return {"config": cfg, "prefix": prefix}


def test_1_pread_safetensors_reader_zero_mmap_direct_3d_slicing_and_bounds_safety(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(11)
    fused_3d = torch.randn((16, 32, 48), generator=g).to(torch.bfloat16)
    fp8 = torch.tensor([0.5, 1.25, 448.0, 0.25], dtype=torch.float8_e4m3fn)
    empty = torch.empty((0, 4), dtype=torch.float32)
    p = tmp_path / "sample.safetensors"
    save_file({"fused": fused_3d, "fp8": fp8, "empty": empty}, str(p), metadata={"tag": "zero-mmap"})

    with scm._PreadSafetensorsFile(p) as pf:
        assert pf.metadata()["tag"] == "zero-mmap"
        assert torch.equal(pf.get_tensor("fused"), fused_3d)
        assert torch.equal(pf.get_tensor("fp8").view(torch.uint8), fp8.view(torch.uint8))
        assert pf.get_tensor("empty").shape == (0, 4)
        # Direct byte-offset 3D leading slice matches exact expert slice bit-for-bit!
        for idx in (0, 7, 15, -1):
            sl = pf.get_leading_slice("fused", idx)
            assert torch.equal(sl, fused_3d[idx])
        with pytest.raises(IndexError):
            pf.get_leading_slice("fused", 16)

    # Truncated safetensors file MUST raise ValueError
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="Truncated"):
        scm._PreadSafetensorsFile(bad)

    # Path traversal in model.safetensors.index.json MUST be blocked!
    evil_dir = tmp_path / "evil_model"
    evil_dir.mkdir()
    (evil_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../sample.safetensors"}}), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes"):
        scm.StreamingCheckpointStore(evil_dir)


def test_2_end_to_end_sharded_per_expert_2d_with_dense_prefix_and_roundtrip_inference(tmp_path: Path) -> None:
    src = tmp_path / "src_hf_moe"
    dst = tmp_path / "dst_compressed"
    built = _make_sharded_per_expert_hf_checkpoint(src, n_moe_layers=2, include_dense_prefix=True)

    manifest = scm.compress_hf_model_streaming(
        src,
        dst,
        top_m_hero=4,
        hero_svd_rank=16,
        cold_shared_rank=8,
        min_hero_cosine=0.9990,
        min_cold_cosine=0.85,
        min_layer_output_cosine=0.990,
        max_ram_gib=10.0,
        reader_backend="auto",
        verbose=False,
    )
    assert manifest["schema"] == scm.MANIFEST_SCHEMA
    assert manifest["reader_zero_mmap"] is True
    assert manifest["gate_passed"] is True
    assert manifest["activated"] is False
    assert manifest["layers_total"] == 3
    assert manifest["layers"][0]["layer_kind"] == "dense"
    assert manifest["layers"][1]["layer_kind"] == "moe"
    assert manifest["layers"][2]["layer_kind"] == "moe"
    assert manifest["min_hero_cosine"] >= 0.9990
    assert manifest["min_layer_output_cosine"] >= 0.990
    assert manifest["mean_cold_bits_per_weight"] <= 2.4
    assert manifest["peak_ram_gib"] < 10.0
    assert len(manifest["manifest_sha256"]) == 64

    # Independent cryptographic & index verification
    ver = scm.verify_compressed_checkpoint(dst)
    assert ver["ok"] is True, ver
    assert ver["verified_shards"] == 4  # 3 layers + 1 global shard

    # Portable config.json stripped host-specific `_name_or_path` & copied tokenizer_config.json
    out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert "_name_or_path" not in out_cfg
    assert out_cfg["helix_moe_compression"]["min_hero_cosine"] >= 0.9990
    assert (dst / "tokenizer_config.json").is_file()

    # Round-trip load compressed MoE Layer 1 from `.safetensors` shard and run forward_moe!
    shard1 = dst / "model-00002-of-00004.safetensors"
    reloaded, passthrough, spec = scm.load_compressed_layer_from_shard(shard1)
    assert reloaded.layer_idx == 1
    assert reloaded.num_experts == 24
    assert "model.layers.1.mlp.shared_expert_gate.weight" in passthrough
    assert "model.layers.1.self_attn.q_proj.weight" in reloaded.backbone_packed

    g = torch.Generator().manual_seed(99)
    x_test = torch.randn((16, 64), generator=g)
    ref1 = built["layer_refs"][1]
    logits = F.linear(x_test, ref1["router_gate"].float())
    probs = F.softmax(logits, dim=-1)
    sv, si = torch.topk(probs, k=8, dim=-1, sorted=True)
    sw = sv / sv.sum(dim=-1, keepdim=True)
    y_dense = EntropyAdaptiveMoERouter.execute_dense_moe(
        x_test, si, sw, ref1["experts_up"], ref1["experts_down"], experts_gate=ref1["experts_gate"],
    )
    y_reloaded, _ = reloaded.forward_moe(x_test, router=None, top_k=8)
    assert _cosine_flat(y_reloaded, y_dense) >= 0.990

    # Also verify live execution with EntropyAdaptiveMoERouter
    router = EntropyAdaptiveMoERouter(tiers=(2, 4, 8), entropy_thresholds=(0.45, 0.78), min_mass_floor=0.90)
    y_adapt, rmeta = reloaded.forward_moe(x_test, router=router)
    assert y_adapt.shape == x_test.shape and torch.isfinite(y_adapt).all()
    assert rmeta["adaptive"] is True


def test_3_fused_3d_expert_bank_and_single_file_checkpoint_across_backends(tmp_path: Path) -> None:
    src = tmp_path / "src_fused_3d"
    _make_single_file_fused_3d_checkpoint(src)

    manifests = {}
    for backend in ("pread", "safe_open"):
        dst = tmp_path / f"out_{backend}"
        m = scm.compress_hf_model_streaming(
            src,
            dst,
            top_m_hero=4,
            hero_svd_rank=16,
            cold_shared_rank=6,
            min_hero_cosine=0.9990,
            min_cold_cosine=0.85,
            min_layer_output_cosine=0.990,
            reader_backend=backend,
            verbose=False,
        )
        assert m["layers"][0]["expert_layout"] == "fused_3d"
        assert m["min_hero_cosine"] >= 0.9990
        assert scm.verify_compressed_checkpoint(dst)["ok"] is True
        reloaded, _, _ = scm.load_compressed_layer_from_shard(dst / "model-00001-of-00002.safetensors")
        y_out, _ = reloaded.forward_moe(torch.randn((8, 64)), top_k=4)
        assert y_out.shape == (8, 64) and torch.isfinite(y_out).all()
        manifests[backend] = m

    # Both reader backends produce identical compression metrics
    assert manifests["pread"]["min_hero_cosine"] == manifests["safe_open"]["min_hero_cosine"]
    assert manifests["pread"]["min_layer_output_cosine"] == manifests["safe_open"]["min_layer_output_cosine"]


def test_4_crash_safe_resume_skips_verified_layers_heals_corruption_and_blocks_config_drift(tmp_path: Path) -> None:
    src = tmp_path / "src_resume"
    dst = tmp_path / "dst_resume"
    _make_sharded_per_expert_hf_checkpoint(src, n_moe_layers=2, include_dense_prefix=False, e_cnt=16)

    # 1. Simulate power loss right after Layer 0 finishes
    def _crash_after_layer0(layer_idx: int, _rep: dict[str, Any]) -> None:
        if layer_idx == 0:
            raise RuntimeError("simulated power loss after layer 0")

    with pytest.raises(RuntimeError, match="simulated power loss"):
        scm.compress_hf_model_streaming(
            src, dst,
            top_m_hero=4, hero_svd_rank=16, cold_shared_rank=6,
            min_hero_cosine=0.9990, min_cold_cosine=0.85, min_layer_output_cosine=0.990,
            layer_hook=_crash_after_layer0, verbose=False,
        )
    assert (dst / "model-00001-of-00003.safetensors").is_file()
    assert not (dst / "model-00002-of-00003.safetensors").exists()
    assert not (dst / "model.safetensors.index.json").exists()
    assert not (dst / "helix_compression_manifest.json").exists()

    # 2. Resume -> MUST skip Layer 0 (SHA-256 verified) and compress only Layer 1 + global shard
    m_resumed = scm.compress_hf_model_streaming(
        src, dst,
        top_m_hero=4, hero_svd_rank=16, cold_shared_rank=6,
        min_hero_cosine=0.9990, min_cold_cosine=0.85, min_layer_output_cosine=0.990,
        resume=True, verbose=False,
    )
    assert m_resumed["layers_resumed"] == [0]
    assert m_resumed["layers_compressed_this_run"] == [1]
    assert scm.verify_compressed_checkpoint(dst)["ok"] is True

    # 3. Corrupt 1 byte inside Layer 0's shard -> verifier catches it, `--resume` heals Layer 0 while skipping Layer 1!
    shard0 = dst / "model-00001-of-00003.safetensors"
    raw = bytearray(shard0.read_bytes())
    raw[-1] ^= 0xFF
    shard0.write_bytes(bytes(raw))
    bad_ver = scm.verify_compressed_checkpoint(dst)
    assert bad_ver["ok"] is False
    assert any("sha256 mismatch" in e for e in bad_ver["errors"])

    m_healed = scm.compress_hf_model_streaming(
        src, dst,
        top_m_hero=4, hero_svd_rank=16, cold_shared_rank=6,
        min_hero_cosine=0.9990, min_cold_cosine=0.85, min_layer_output_cosine=0.990,
        resume=True, verbose=False,
    )
    assert m_healed["layers_resumed"] == [1]
    assert m_healed["layers_compressed_this_run"] == [0]
    assert scm.verify_compressed_checkpoint(dst)["ok"] is True

    # 4. Config drift during `--resume` MUST fail closed!
    with pytest.raises(ValueError, match="compression settings changed"):
        scm.compress_hf_model_streaming(
            src, dst,
            top_m_hero=4, hero_svd_rank=8, cold_shared_rank=6,
            min_hero_cosine=0.9990, min_cold_cosine=0.85, min_layer_output_cosine=0.990,
            resume=True, verbose=False,
        )


def test_5_fail_closed_gates_refuse_cosine_and_ram_breaches_without_writing_shards(tmp_path: Path) -> None:
    src = tmp_path / "src_fail"
    _make_sharded_per_expert_hf_checkpoint(src, n_moe_layers=1, include_dense_prefix=False, e_cnt=16)

    # A. Impossible Hero cosine threshold with auto_escalate=False -> CompressionGateError + 0 shards written
    dst_cos = tmp_path / "dst_fail_cos"
    with pytest.raises(CompressionGateError, match="hero_cosine"):
        scm.compress_hf_model_streaming(
            src, dst_cos,
            top_m_hero=2, hero_svd_rank=2, cold_shared_rank=4,
            min_hero_cosine=0.9999999, auto_escalate=False, verbose=False,
        )
    assert list(dst_cos.glob("*.safetensors")) == []
    assert not (dst_cos / "model.safetensors.index.json").exists()
    assert not (dst_cos / "helix_compression_manifest.json").exists()

    # B. Peak RAM budget breach -> CompressionGateError + 0 shards written
    dst_ram = tmp_path / "dst_fail_ram"
    with pytest.raises(CompressionGateError, match="peak_ram_gib"):
        scm.compress_hf_model_streaming(
            src, dst_ram,
            top_m_hero=2, hero_svd_rank=8, cold_shared_rank=4,
            min_hero_cosine=0.90, min_cold_cosine=0.50, min_layer_output_cosine=0.50,
            max_ram_gib=1e-6, auto_escalate=False, verbose=False,
        )
    assert list(dst_ram.glob("*.safetensors")) == []
    assert not (dst_ram / "helix_compression_manifest.json").exists()

    # C. CLI exits with code 2 on fail-closed gate breach
    rc = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(tmp_path / "dst_cli_fail"),
        "--top-m-hero", "2",
        "--hero-svd-rank", "2",
        "--min-hero-cosine", "0.9999999",
        "--no-auto-escalate",
    ])
    assert rc == 2


def test_6_dry_run_budget_presets_custom_config_and_chunked_global_shards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # A. CLI `--dry-run-budget --json` across 35B -> 671B presets
    for preset, expect_fit, min_b, max_b in (
        ("qwen4-35b-a3b", True, 30.0, 40.0),
        ("glm-355b-moe", True, 330.0, 370.0),
        ("qwen-397b-moe", True, 385.0, 410.0),
        ("deepseek-v3-671b", False, 650.0, 690.0),
    ):
        rc = scm.main(["--dry-run-budget", "--preset", preset, "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert min_b <= payload["total_params_b"] <= max_b, payload
        assert payload["streaming_fits_under_10gb"] is True
        assert payload["spark_fits_128gb_resident"] is expect_fit
        assert 1.7 <= payload["blended_bits_per_weight"] <= 2.6
        assert payload["active_decode_bw_reduction_x"] >= 4.5

    # B. Standalone HF config.json dry-run (nested text_config)
    custom_cfg = tmp_path / "custom_400b_config.json"
    custom_cfg.write_text(json.dumps({
        "model_type": "custom_vl",
        "text_config": {
            "num_hidden_layers": 80,
            "hidden_size": 5120,
            "moe_intermediate_size": 1536,
            "num_experts": 192,
            "num_experts_per_tok": 8,
            "vocab_size": 152064,
        },
    }), encoding="utf-8")
    rc = scm.main(["--dry-run-budget", "--config", str(custom_cfg), "--json"])
    assert rc == 0
    b_custom = json.loads(capsys.readouterr().out)
    assert b_custom["compressed_total_gib"] < 100.0
    assert b_custom["spark_fits_128gb_resident"] is True

    # C. Chunked global shards (`max_global_shard_bytes=16384`) + `compress_embeddings=True` + CLI `--verify`
    src = tmp_path / "src_chunked_global"
    dst = tmp_path / "dst_chunked_global"
    _make_sharded_per_expert_hf_checkpoint(src, n_moe_layers=1, include_dense_prefix=False, e_cnt=16)
    m = scm.compress_hf_model_streaming(
        src, dst,
        top_m_hero=4, hero_svd_rank=16, cold_shared_rank=6,
        min_hero_cosine=0.9990, min_cold_cosine=0.85, min_layer_output_cosine=0.990,
        compress_embeddings=True,
        max_global_shard_bytes=16384,  # Forces embed_tokens + lm_head into separate bounded global shards!
        verbose=False,
    )
    global_shards = [s for s in m["shards"] if s["kind"] == "global"]
    assert len(global_shards) >= 2
    rc_v = scm.main(["--verify", str(dst)])
    assert rc_v == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["ok"] is True


def test_7_compounding_e8_shared_basis_and_3tier_warm_e8_roundtrip_and_fidelity(tmp_path: Path) -> None:
    """Sprint 3: 3-tier Hero(NVFP4+LoRC) + Warm(e8_2bit+Tower) + Cold(e8_1p6bit+shared_basis) round-trip."""
    src = tmp_path / "src_e8_3tier"
    dst_stacked = tmp_path / "dst_e8_stacked"
    dst_unstacked = tmp_path / "dst_e8_unstacked"
    built = _make_sharded_per_expert_hf_checkpoint(src, n_moe_layers=1, include_dense_prefix=False, e_cnt=24)

    m_stacked = scm.compress_hf_model_streaming(
        src,
        dst_stacked,
        top_m_hero=4,
        top_m_warm=4,
        hero_svd_rank=16,
        warm_tower_rank=16,
        cold_shared_rank=8,
        warm_codec="e8_2bit",
        cold_codec="e8_1p6bit",
        stack_shared_basis=True,
        min_hero_cosine=0.9990,
        min_warm_cosine=0.980,
        min_cold_cosine=0.88,
        min_layer_output_cosine=0.990,
        max_ram_gib=10.0,
        verbose=False,
    )
    assert m_stacked["warm_codec"] == "e8_2bit"
    assert m_stacked["cold_codec"] == "e8_1p6bit"
    assert m_stacked["stack_shared_basis"] is True
    assert m_stacked["layers"][0]["hero_count"] == 4
    assert m_stacked["layers"][0]["warm_count"] == 4
    assert m_stacked["layers"][0]["cold_count"] == 16
    assert m_stacked["min_hero_cosine"] >= 0.9990
    assert m_stacked["min_warm_cosine"] is not None and m_stacked["min_warm_cosine"] >= 0.980
    assert m_stacked["min_layer_output_cosine"] >= 0.990
    assert m_stacked["peak_ram_gib"] < 10.0
    assert scm.verify_compressed_checkpoint(dst_stacked)["ok"] is True

    # Reload compressed shard from disk and verify BOTH `e8_lattice` (Warm) and `cold_shared_basis_e8` (Cold)
    shard0 = dst_stacked / "model-00001-of-00002.safetensors"
    reloaded, _, spec = scm.load_compressed_layer_from_shard(shard0)
    assert isinstance(reloaded, CompressedMoELayer)
    assert isinstance(reloaded, scm.HybridE8CompressedMoELayer)
    assert len(reloaded.warm_expert_ids) == 4
    assert all(v["kind"] == "e8_lattice" for v in spec["warm_up"].values())
    assert spec["cold_up"]["kind"] == "cold_shared_basis_e8"
    assert spec["cold_up"]["e8_mode"] == "e8_1p6bit"
    assert spec["cold_down"]["kind"] == "cold_shared_basis_e8"
    assert spec["cold_gate"]["kind"] == "cold_shared_basis_e8"

    # End-to-end inference from disk matches dense BF16 reference >= 0.990 cosine
    g = torch.Generator().manual_seed(123)
    x_test = torch.randn((16, 64), generator=g)
    ref0 = built["layer_refs"][0]
    logits = F.linear(x_test, ref0["router_gate"].float())
    probs = F.softmax(logits, dim=-1)
    sv, si = torch.topk(probs, k=8, dim=-1, sorted=True)
    sw = sv / sv.sum(dim=-1, keepdim=True)
    y_dense = EntropyAdaptiveMoERouter.execute_dense_moe(
        x_test, si, sw, ref0["experts_up"], ref0["experts_down"], experts_gate=ref0["experts_gate"],
    )
    y_reloaded, _ = reloaded.forward_moe(x_test, router=None, top_k=8)
    assert _cosine_flat(y_reloaded, y_dense) >= 0.990

    # Also works seamlessly with EntropyAdaptiveMoERouter
    router = EntropyAdaptiveMoERouter(tiers=(2, 4, 8), entropy_thresholds=(0.45, 0.78), min_mass_floor=0.90)
    y_adapt, rmeta = reloaded.forward_moe(x_test, router=router)
    assert y_adapt.shape == x_test.shape and torch.isfinite(y_adapt).all()
    assert rmeta["adaptive"] is True

    # Stacking shared-basis underneath E8 strictly beats unstacked E8 on structured Cold experts!
    m_unstacked = scm.compress_hf_model_streaming(
        src,
        dst_unstacked,
        top_m_hero=4,
        top_m_warm=4,
        hero_svd_rank=16,
        warm_tower_rank=16,
        cold_shared_rank=8,
        warm_codec="e8_2bit",
        cold_codec="e8_1p6bit",
        stack_shared_basis=False,
        min_hero_cosine=0.9990,
        min_warm_cosine=0.980,
        min_cold_cosine=0.80,
        # Strictly held-out OOS evaluation honestly measures ~0.934 for unstacked e8_1p6bit
        # (vs inflated ~0.957 when evaluated in-sample on calibration tokens) while stacked hits >=0.990!
        min_layer_output_cosine=0.92,
        verbose=False,
    )
    assert m_stacked["layers"][0]["cold_min_cosine"] > m_unstacked["layers"][0]["cold_min_cosine"] + 0.03
    assert m_stacked["min_layer_output_cosine"] > m_unstacked["min_layer_output_cosine"] + 0.04


def test_8_unstacked_e8_1bit_and_e8_2bit_tucker_cli_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Sprint 3 CLI: DeepSeek-style e8_1p6bit warm + e8_1bit unstacked cold, plus e8_2bit Tucker U16."""
    src = tmp_path / "src_cli_e8"
    _make_sharded_per_expert_hf_checkpoint(src, n_moe_layers=1, include_dense_prefix=False, e_cnt=16)

    # A. DeepSeek-671B 1.31 b/w recipe via CLI flags (unstacked e8_1bit cold + e8_1p6bit warm)
    dst_1b = tmp_path / "dst_e8_1bit"
    rc = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_1b),
        "--top-m-hero", "2",
        "--top-m-warm", "4",
        "--hero-svd-rank", "16",
        "--warm-tower-rank", "16",
        "--warm-codec", "e8_1p6bit",
        "--cold-codec", "e8_1bit",
        "--no-stack-shared-basis",
        "--min-hero-cosine", "0.9990",
        "--min-cold-cosine", "0.75",
        "--min-layer-output-cosine", "0.85",
        "--json",
    ])
    assert rc == 0
    m_1b = json.loads(capsys.readouterr().out)
    assert m_1b["warm_codec"] == "e8_1p6bit"
    assert m_1b["cold_codec"] == "e8_1bit"
    assert m_1b["stack_shared_basis"] is False
    assert scm.verify_compressed_checkpoint(dst_1b)["ok"] is True

    # A2. Stacking `--stack-shared-basis` onto `e8_1bit` jumps layer output cosine dramatically!
    dst_1b_stacked = tmp_path / "dst_e8_1bit_stacked"
    rc_1bs = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_1b_stacked),
        "--top-m-hero", "2",
        "--top-m-warm", "4",
        "--hero-svd-rank", "16",
        "--warm-tower-rank", "16",
        "--cold-shared-rank", "8",
        "--warm-codec", "e8_1p6bit",
        "--cold-codec", "e8_1bit",
        "--stack-shared-basis",
        "--min-hero-cosine", "0.9990",
        "--min-layer-output-cosine", "0.980",
        "--json",
    ])
    assert rc_1bs == 0
    m_1bs = json.loads(capsys.readouterr().out)
    assert m_1bs["min_layer_output_cosine"] > m_1b["min_layer_output_cosine"] + 0.08
    assert scm.verify_compressed_checkpoint(dst_1b_stacked)["ok"] is True

    reloaded_1b, _, spec_1b = scm.load_compressed_layer_from_shard(dst_1b / "model-00001-of-00002.safetensors")
    assert spec_1b["cold_up"]["kind"] == "e8_lattice"
    assert spec_1b["cold_up"]["e8_mode"] == "e8_1bit"
    y_1b, _ = reloaded_1b.forward_moe(torch.randn((8, 64)), top_k=8)
    assert y_1b.shape == (8, 64) and torch.isfinite(y_1b).all()

    # B. e8_2bit (native U16 uint16) + `--stack-shared-basis` + Tucker core round-trip
    dst_2b = tmp_path / "dst_e8_2bit_tucker"
    rc2 = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_2b),
        "--top-m-hero", "2",
        "--top-m-warm", "2",
        "--cold-shared-rank", "6",
        "--cold-core-mode", "tucker",
        "--warm-codec", "e8_2bit",
        "--cold-codec", "e8_2bit",
        "--stack-shared-basis",
        "--min-hero-cosine", "0.9990",
        "--min-layer-output-cosine", "0.990",
        "--json",
    ])
    assert rc2 == 0
    m_2b = json.loads(capsys.readouterr().out)
    assert m_2b["cold_codec"] == "e8_2bit"
    assert m_2b["stack_shared_basis"] is True
    assert scm.verify_compressed_checkpoint(dst_2b)["ok"] is True
    reloaded_2b, _, spec_2b = scm.load_compressed_layer_from_shard(dst_2b / "model-00001-of-00002.safetensors")
    assert spec_2b["cold_up"]["kind"] == "cold_shared_basis_e8"
    assert spec_2b["cold_up"]["e8_mode"] == "e8_2bit"
    assert spec_2b["cold_up"]["core_mode"] == "tucker"
    y_2b, _ = reloaded_2b.forward_moe(torch.randn((8, 64)), top_k=8)
    assert y_2b.shape == (8, 64) and torch.isfinite(y_2b).all()

    # C. `bitnet158` without shared-basis MUST fail fast with ValueError
    with pytest.raises(ValueError, match="requires shared-basis"):
        scm.compress_hf_model_streaming(
            src, tmp_path / "dst_bad_bn",
            cold_codec="bitnet158", stack_shared_basis=False, verbose=False,
        )


def test_9_resume_blocks_codec_drift_and_fail_closed_warm_e8_gate(tmp_path: Path) -> None:
    """Sprint 3: `--resume` rejects E8/BitNet codec drift; Warm E8 cosine breach fails closed."""
    src = tmp_path / "src_drift"
    dst = tmp_path / "dst_drift"
    _make_sharded_per_expert_hf_checkpoint(src, n_moe_layers=2, include_dense_prefix=False, e_cnt=16)

    def _stop_after_0(layer_idx: int, _rep: dict[str, Any]) -> None:
        if layer_idx == 0:
            raise RuntimeError("stop after layer 0")

    with pytest.raises(RuntimeError, match="stop after layer 0"):
        scm.compress_hf_model_streaming(
            src, dst,
            top_m_hero=2, top_m_warm=2, cold_shared_rank=6,
            warm_codec="e8_2bit", cold_codec="e8_1p6bit", stack_shared_basis=True,
            min_hero_cosine=0.9990, min_warm_cosine=0.980, min_layer_output_cosine=0.990,
            layer_hook=_stop_after_0, verbose=False,
        )

    # Switching cold_codec, warm_codec, or stack_shared_basis during `--resume` MUST fail closed!
    for override in (
        {"cold_codec": "e8_1bit"},
        {"warm_codec": "e8_1p6bit"},
        {"stack_shared_basis": False},
    ):
        kw = {
            "top_m_hero": 2, "top_m_warm": 2, "cold_shared_rank": 6,
            "warm_codec": "e8_2bit", "cold_codec": "e8_1p6bit", "stack_shared_basis": True,
            "min_hero_cosine": 0.9990, "min_warm_cosine": 0.980, "min_layer_output_cosine": 0.990,
            "resume": True, "verbose": False,
        }
        kw.update(override)
        with pytest.raises(ValueError, match="compression settings changed"):
            scm.compress_hf_model_streaming(src, dst, **kw)  # type: ignore[arg-type]

    # Fail-closed Warm E8 cosine breach writes ZERO shards/manifests
    dst_fail = tmp_path / "dst_warm_fail"
    with pytest.raises(CompressionGateError, match="warm_cosine"):
        scm.compress_hf_model_streaming(
            src, dst_fail,
            top_m_hero=2, top_m_warm=2, warm_tower_rank=0,
            warm_codec="e8_1p6bit", cold_codec="e8_1p6bit", stack_shared_basis=True,
            min_hero_cosine=0.90, min_warm_cosine=0.999999, auto_escalate=False, verbose=False,
        )
    assert list(dst_fail.glob("*.safetensors")) == []
    assert not (dst_fail / "helix_compression_manifest.json").exists()


def test_10_dry_run_budget_e8_deepseek_671b_fits_spark_and_preset_all_matrix(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Sprint 3: `--dry-run-budget --preset all` proves Qwen4-35B & DeepSeek-671B E8 128 GB Spark fit."""
    rc = scm.main(["--dry-run-budget", "--preset", "all", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    rows = payload["rows"]
    assert len(rows) >= 8

    # Qwen4-35B rows: both BitNet and E8 fit with >115 GiB free and <1 GiB stream RAM
    q4_rows = [r for r in rows if r["model_name"] == "qwen4-35b-a3b"]
    assert len(q4_rows) >= 3
    assert all(r["spark_fits_128gb_resident"] and r["streaming_fits_under_10gb"] for r in q4_rows)
    assert any(r["cold_codec"] == "e8_1bit" and r["compressed_total_gib"] < 7.5 for r in q4_rows)

    # DeepSeek-671B rows: BitNet-1.58b exceeds 128 GB, while E8-1.6b warm + E8-1b cold FITS 128 GB Spark!
    ds_rows = [r for r in rows if r["model_name"] == "deepseek-v3-671b"]
    ds_bn = [r for r in ds_rows if r["cold_codec"] == "bitnet158"]
    ds_e8 = [r for r in ds_rows if r["cold_codec"] == "e8_1bit"]
    assert ds_bn and ds_bn[0]["spark_fits_128gb_resident"] is False
    assert len(ds_e8) >= 2
    for r in ds_e8:
        assert r["spark_fits_128gb_resident"] is True, r
        assert r["compressed_total_gib"] < 110.0
        assert r["spark_free_headroom_gib"] > 20.0
        assert r["streaming_fits_under_10gb"] is True
        assert r["estimated_streaming_peak_ram_gib"] < 5.0

    # Direct single-preset CLI with Sprint 3 flags
    rc_ds = scm.main([
        "--dry-run-budget",
        "--preset", "deepseek-v3-671b",
        "--top-m-hero", "8",
        "--top-m-warm", "32",
        "--warm-codec", "e8_1p6bit",
        "--cold-codec", "e8_1bit",
        "--stack-shared-basis",
        "--compress-embeddings",
        "--json",
    ])
    assert rc_ds == 0
    ds_one = json.loads(capsys.readouterr().out)
    assert ds_one["spark_fits_128gb_resident"] is True
    assert ds_one["cold_scheme"] == "e8_1bit+shared_basis"
    assert ds_one["warm_codec"] == "e8_1p6bit"
    assert ds_one["compressed_total_gib"] < 110.0


def _make_correlated_128e_omni_hf_checkpoint(
    model_dir: Path,
    *,
    e_cnt: int = 128,
    d_model: int = 128,
    h_inter: int = 64,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build a 128-expert correlated MoE HF checkpoint (fused 3D) + auxiliary Omni cortical keys."""
    model_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)

    cfg = {
        "model_type": "kimi_k3_pro",
        "architectures": ["DeepseekV3ForCausalLM"],
        "num_hidden_layers": 1,
        "hidden_size": d_model,
        "intermediate_size": h_inter,
        "moe_intermediate_size": h_inter,
        "n_routed_experts": e_cnt,
        "num_experts_per_tok": 8,
        "vocab_size": 64,
        "first_k_dense_replace": 0,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    w_up, x_act = make_synthetic_correlated_moe_layer(
        num_experts=e_cnt,
        out_features=h_inter,
        in_features=d_model,
        num_tokens=64,
        shared_rank=4,
        motif_dim=16,
        seed=seed,
    )
    w_gt, _ = make_synthetic_correlated_moe_layer(
        num_experts=e_cnt,
        out_features=h_inter,
        in_features=d_model,
        num_tokens=64,
        shared_rank=4,
        motif_dim=16,
        seed=seed + 101,
    )
    w_dn, _ = make_synthetic_correlated_moe_layer(
        num_experts=e_cnt,
        out_features=d_model,
        in_features=h_inter,
        num_tokens=64,
        shared_rank=4,
        motif_dim=16,
        seed=seed + 202,
    )
    w_up_bf16 = w_up.to(torch.bfloat16).contiguous()
    w_gt_bf16 = w_gt.to(torch.bfloat16).contiguous()
    w_dn_bf16 = w_dn.to(torch.bfloat16).contiguous()
    router_gate = (torch.randn((e_cnt, d_model), generator=g) * 0.25).to(torch.bfloat16)

    prefix = "model.layers.0"
    tensors = {
        "model.embed_tokens.weight": (
            torch.randn((64, 12), generator=g) @ torch.randn((12, d_model), generator=g) * 0.08
        ).to(torch.bfloat16),
        "model.norm.weight": torch.ones((d_model,), dtype=torch.bfloat16),
        "omni_cortex.vision_proj.weight": (
            torch.randn((32, 8), generator=g) @ torch.randn((8, d_model), generator=g) * 0.05
        ).to(torch.bfloat16),
        "voice_identity.speaker_emb.weight": (
            torch.randn((16, 8), generator=g) @ torch.randn((8, d_model), generator=g) * 0.05
        ).to(torch.bfloat16),
        f"{prefix}.input_layernorm.weight": torch.ones((d_model,), dtype=torch.bfloat16),
        f"{prefix}.mlp.gate.weight": router_gate,
        f"{prefix}.mlp.experts.gate_up_proj": torch.cat((w_gt_bf16, w_up_bf16), dim=1).contiguous(),
        f"{prefix}.mlp.experts.down_proj": w_dn_bf16,
    }
    save_file(tensors, str(model_dir / "model.safetensors"))
    return {
        "config": cfg,
        "router_gate": router_gate,
        "experts_up": w_up_bf16,
        "experts_gate": w_gt_bf16,
        "experts_down": w_dn_bf16,
        "x_act": x_act,
    }


def _assert_bit_exact_re_serialization(
    reloaded: scm.HybridE8CompressedMoELayer,
    passthrough: dict[str, torch.Tensor],
    spec: dict[str, Any],
    tmp_dir: Path,
    *,
    x_test: torch.Tensor,
    top_k: int = 8,
    expected_dispatch_key: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Re-serialize reloaded layer into a second `.safetensors` shard and prove 0.0-diff bit-exact reload."""
    t_out, spec_out = scm.serialize_compressed_layer(
        reloaded,
        layer_prefix=str(spec["layer_prefix"]),
        router_key=str(spec.get("router_key") or ""),
        passthrough_tensors=passthrough,
        layer_kind=str(spec.get("layer_kind", "moe")),
    )
    shard2 = tmp_dir / "roundtrip_verify.safetensors"
    scm._atomic_save_safetensors(
        shard2,
        t_out,
        metadata={
            "format": scm.INDEX_FORMAT,
            "helix_layer_spec": json.dumps(spec_out, separators=(",", ":"), ensure_ascii=False),
        },
    )
    reloaded2, _, _ = scm.load_compressed_layer_from_shard(shard2)
    assert isinstance(reloaded2, scm.HybridE8CompressedMoELayer)

    for eid in reloaded.cold_expert_ids[:4]:
        u1, d1, g1 = reloaded.reconstruct_expert_mats(eid)
        u2, d2, g2 = reloaded2.reconstruct_expert_mats(eid)
        assert float((u1 - u2).abs().max().item()) == 0.0
        assert float((d1 - d2).abs().max().item()) == 0.0
        if g1 is not None:
            assert g2 is not None and float((g1 - g2).abs().max().item()) == 0.0

    y1, meta1 = reloaded.forward_moe(x_test, router=None, top_k=top_k)
    y2, _ = reloaded2.forward_moe(x_test, router=None, top_k=top_k)
    assert float((y1 - y2).abs().max().item()) == 0.0
    assert meta1["kernel_dispatch"][expected_dispatch_key] > 0
    return y1, meta1


def test_11_wave6_kimi_k2_1t_and_kimi_k3_1_pro_dry_run_budgets_and_modes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 6 Wall #1: Kimi-K2-1T (1.03T) & Kimi-K3-1-Pro (2.94T, 896E) fit 128 GB Spark in < 8 GiB RAM."""
    rc_k2 = scm.main([
        "--dry-run-budget", "--preset", "kimi-k2-1t", "--stack-all", "--compress-mode", "llm", "--json",
    ])
    assert rc_k2 == 0
    b_k2 = json.loads(capsys.readouterr().out)
    assert 1000.0 <= b_k2["total_params_b"] <= 1060.0
    assert b_k2["num_experts"] == 384
    assert b_k2["stack_all"] is True
    assert b_k2["unified_codec"] == "cross_expert_motif"
    assert b_k2["compress_mode"] == "llm"
    assert b_k2["omni_cortex_gib"] == 0.0
    assert b_k2["kv_codec_recommended"] == "e8_kv_phi_shell"
    assert 20.0 <= b_k2["compressed_total_gib"] <= 32.0
    assert b_k2["streaming_fits_under_8gb"] is True
    assert b_k2["estimated_streaming_peak_ram_gib"] < 8.0
    assert b_k2["spark_fits_128gb_resident"] is True

    rc_k3_llm = scm.main([
        "--dry-run-budget", "--preset", "kimi-k3-1-pro", "--stack-all", "--compress-mode", "llm", "--json",
    ])
    assert rc_k3_llm == 0
    b_k3_llm = json.loads(capsys.readouterr().out)
    assert 2900.0 <= b_k3_llm["total_params_b"] <= 3000.0
    assert b_k3_llm["num_experts"] == 896
    assert 58.0 <= b_k3_llm["compressed_total_gib"] <= 70.0
    assert b_k3_llm["compression_vs_bf16_x"] >= 75.0
    assert b_k3_llm["streaming_fits_under_8gb"] is True
    assert b_k3_llm["estimated_streaming_peak_ram_gib"] < 8.0
    assert b_k3_llm["spark_fits_128gb_resident"] is True
    assert b_k3_llm["spark_free_headroom_gib"] > 55.0

    rc_k3_omni = scm.main([
        "--dry-run-budget", "--preset", "kimi-k3-1-pro", "--stack-all", "--compress-mode", "omni", "--json",
    ])
    assert rc_k3_omni == 0
    b_k3_omni = json.loads(capsys.readouterr().out)
    assert b_k3_omni["compress_mode"] == "omni"
    assert b_k3_omni["omni_cortex_gib"] == pytest.approx(0.18, abs=0.01)
    assert b_k3_omni["compressed_total_gib"] - b_k3_llm["compressed_total_gib"] == pytest.approx(0.18, abs=0.02)
    assert b_k3_omni["spark_fits_128gb_resident"] is True
    assert b_k3_omni["streaming_fits_under_8gb"] is True

    # Formatted table output includes mode, Omni Cortex delta, and < 8 GiB badge
    rc_txt = scm.main([
        "--dry-run-budget", "--preset", "kimi-k3-1-pro", "--stack-all", "--compress-mode", "omni",
    ])
    assert rc_txt == 0
    txt = capsys.readouterr().out
    assert "kimi-k3-1-pro" in txt
    assert "OK < 8 GiB" in txt
    assert "Omni Cortex=+0.18 GiB" in txt
    assert "e8_kv_phi_shell" in txt

    # `--preset all` matrix includes all 13 rows spanning Qwen4-35B -> Kimi-K3-1-Pro (2.94T)
    rc_all = scm.main(["--dry-run-budget", "--preset", "all", "--json"])
    assert rc_all == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert len(rows) >= 13
    k3_rows = [r for r in rows if r["model_name"] == "kimi-k3-1-pro"]
    assert len(k3_rows) >= 2
    assert {r["compress_mode"] for r in k3_rows} == {"llm", "omni"}
    assert all(r["spark_fits_128gb_resident"] and r["streaming_fits_under_8gb"] for r in k3_rows)


def test_12_wave6_frontier_codecs_e8_tans_ldlq_and_leech24_tans_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 6 Wall #1: `--codec e8_tans_ldlq` (>= 0.990) & `--codec leech24_tans` (100% valid Lambda_24) round-trip."""
    src = tmp_path / "src_frontier"
    built = _make_sharded_per_expert_hf_checkpoint(
        src, n_moe_layers=1, include_dense_prefix=False, e_cnt=16, d_model=48, h_inter=48, seed=2026,
    )
    g = torch.Generator().manual_seed(42)
    x_test = torch.randn((16, 48), generator=g)
    ref0 = built["layer_refs"][0]
    logits = F.linear(x_test, ref0["router_gate"].float())
    probs = F.softmax(logits, dim=-1)
    sv, si = torch.topk(probs, k=8, dim=-1, sorted=True)
    sw = sv / sv.sum(dim=-1, keepdim=True)
    y_dense = EntropyAdaptiveMoERouter.execute_dense_moe(
        x_test, si, sw, ref0["experts_up"], ref0["experts_down"], experts_gate=ref0["experts_gate"],
    )

    # A. `--codec e8_tans_ldlq`: Shared-Basis + Block-8 Hessian LDLQ E8 + 32-way tANS (cos >= 0.990!)
    dst_tans = tmp_path / "dst_e8_tans_ldlq"
    rc_tans = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_tans),
        "--codec", "e8_tans_ldlq",
        "--top-m-hero", "2",
        "--top-m-warm", "2",
        "--cold-shared-rank", "8",
        "--min-hero-cosine", "0.9990",
        "--min-cold-cosine", "0.990",
        "--min-layer-output-cosine", "0.990",
        "--json",
    ])
    assert rc_tans == 0
    m_tans = json.loads(capsys.readouterr().out)
    assert m_tans["unified_codec"] == "e8_tans_ldlq"
    assert m_tans["cold_codec"] == "e8_tans_ldlq"
    assert m_tans["min_layer_output_cosine"] >= 0.990
    assert m_tans["layers"][0]["cold_min_cosine"] >= 0.990
    assert scm.verify_compressed_checkpoint(dst_tans)["ok"] is True

    rel_tans, pt_tans, spec_tans = scm.load_compressed_layer_from_shard(dst_tans / "model-00001-of-00002.safetensors")
    assert isinstance(rel_tans, scm.HybridE8CompressedMoELayer)
    assert spec_tans["cold_up"]["kind"] == "cold_shared_basis_e8_tans_ldlq"
    assert spec_tans["cold_down"]["kind"] == "cold_shared_basis_e8_tans_ldlq"
    assert spec_tans["cold_gate"]["kind"] == "cold_shared_basis_e8_tans_ldlq"
    y_tans, _ = _assert_bit_exact_re_serialization(
        rel_tans, pt_tans, spec_tans, tmp_path / "rt_tans",
        x_test=x_test, top_k=8, expected_dispatch_key="e8_tans_ldlq",
    )
    assert _cosine_flat(y_tans, y_dense) >= 0.990

    # B. `--codec leech24_tans`: Shared-Basis + exact 24-D Conway-Sloane Lambda_24 + SO(24) + 32-way tANS
    dst_l24 = tmp_path / "dst_leech24_tans"
    rc_l24 = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_l24),
        "--codec", "leech24_tans",
        "--top-m-hero", "2",
        "--top-m-warm", "0",
        "--cold-shared-rank", "8",
        "--min-hero-cosine", "0.9990",
        "--min-cold-cosine", "0.950",
        "--min-layer-output-cosine", "0.960",
        "--json",
    ])
    assert rc_l24 == 0
    m_l24 = json.loads(capsys.readouterr().out)
    assert m_l24["unified_codec"] == "leech24_tans"
    assert m_l24["cold_codec"] == "leech24_tans"
    assert m_l24["min_layer_output_cosine"] >= 0.960
    assert scm.verify_compressed_checkpoint(dst_l24)["ok"] is True

    rel_l24, pt_l24, spec_l24 = scm.load_compressed_layer_from_shard(dst_l24 / "model-00001-of-00002.safetensors")
    assert isinstance(rel_l24, scm.HybridE8CompressedMoELayer)
    assert spec_l24["cold_up"]["kind"] == "cold_shared_basis_leech24_tans"
    assert isinstance(rel_l24.cold_e8_up, scm.PackedColdLeech24MoEGroup)

    # Verify 100% valid Conway-Sloane Lambda_24 points on reloaded experts!
    for eid in sorted(rel_l24.cold_e8_up.experts.keys())[:4]:
        pts, _ = decode_leech24_points_from_tans(rel_l24.cold_e8_up.experts[eid].residual_leech24)
        assert bool(is_valid_leech24_point(pts.reshape(-1, 24)).all().item())

    y_l24, _ = _assert_bit_exact_re_serialization(
        rel_l24, pt_l24, spec_l24, tmp_path / "rt_l24",
        x_test=x_test, top_k=8, expected_dispatch_key="leech24_tans",
    )
    assert _cosine_flat(y_l24, y_dense) >= 0.960


def test_13_wave6_cross_expert_motif_stack_all_sub_0p30_bpw_and_llm_vs_omni_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 6 Wall #1: `--stack-all` hits <= 0.30 b/w & >= 0.960 cos, isolates llm vs omni, and fails closed."""
    src = tmp_path / "src_256e_omni"
    built = _make_correlated_128e_omni_hf_checkpoint(src, e_cnt=256, d_model=128, h_inter=128, seed=2026)

    x_test = built["x_act"][:16].float()
    logits = F.linear(x_test, built["router_gate"].float())
    probs = F.softmax(logits, dim=-1)
    sv, si = torch.topk(probs, k=8, dim=-1, sorted=True)
    sw = sv / sv.sum(dim=-1, keepdim=True)
    y_dense = EntropyAdaptiveMoERouter.execute_dense_moe(
        x_test, si, sw, built["experts_up"], built["experts_down"], experts_gate=built["experts_gate"],
    )

    # A. Pure LLM Release (`--stack-all --compress-mode llm`): <= 0.30 b/w, >= 0.960 cos, strips omni_cortex.*
    dst_llm = tmp_path / "dst_stack_all_llm"
    rc_llm = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_llm),
        "--stack-all",
        "--compress-mode", "llm",
        "--top-m-hero", "0",
        "--top-m-warm", "0",
        "--max-cold-bpw", "0.30",
        "--min-cold-cosine", "0.960",
        "--min-layer-output-cosine", "0.960",
        "--json",
    ])
    assert rc_llm == 0
    m_llm = json.loads(capsys.readouterr().out)
    assert m_llm["stack_all"] is True
    assert m_llm["unified_codec"] == "cross_expert_motif"
    assert m_llm["cold_codec"] == "cross_expert_motif"
    assert m_llm["compress_mode"] == "llm"
    assert m_llm["omni_release_ready"] is False
    assert m_llm["mean_cold_bits_per_weight"] <= 0.30
    assert m_llm["layers"][0]["cold_min_cosine"] >= 0.960
    assert m_llm["min_layer_output_cosine"] >= 0.960
    assert m_llm["peak_ram_gib"] < 8.0
    assert m_llm["stripped_omni_keys"] == ["omni_cortex.vision_proj.weight", "voice_identity.speaker_emb.weight"]
    assert m_llm["preserved_omni_keys"] == []
    assert scm.verify_compressed_checkpoint(dst_llm)["ok"] is True

    idx_llm = json.loads((dst_llm / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert not any(k.startswith("omni_cortex.") or k.startswith("voice_identity.") for k in idx_llm["weight_map"])

    rel_m, pt_m, spec_m = scm.load_compressed_layer_from_shard(dst_llm / "model-00001-of-00002.safetensors")
    assert isinstance(rel_m, scm.HybridE8CompressedMoELayer)
    assert spec_m["cold_up"]["kind"] == "cold_cross_expert_motif"
    assert spec_m["cold_down"]["kind"] == "cold_cross_expert_motif"
    assert spec_m["cold_gate"]["kind"] == "cold_cross_expert_motif"
    y_m, _ = _assert_bit_exact_re_serialization(
        rel_m, pt_m, spec_m, tmp_path / "rt_motif",
        x_test=x_test, top_k=8, expected_dispatch_key="cross_expert_motif",
    )
    assert _cosine_flat(y_m, y_dense) >= 0.960

    # B. Full Omni Release (`--stack-all --compress-mode omni`): preserves omni_cortex.* + stamps omni_release_ready
    dst_omni = tmp_path / "dst_stack_all_omni"
    rc_omni = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_omni),
        "--stack-all",
        "--compress-mode", "omni",
        "--top-m-hero", "0",
        "--top-m-warm", "0",
        "--max-cold-bpw", "0.30",
        "--json",
    ])
    assert rc_omni == 0
    m_omni = json.loads(capsys.readouterr().out)
    assert m_omni["compress_mode"] == "omni"
    assert m_omni["omni_release_ready"] is True
    assert m_omni["kv_codec_recommended"] == "e8_kv_phi_shell"
    assert m_omni["stripped_omni_keys"] == []
    assert m_omni["preserved_omni_keys"] == ["omni_cortex.vision_proj.weight", "voice_identity.speaker_emb.weight"]
    assert scm.verify_compressed_checkpoint(dst_omni)["ok"] is True

    idx_omni = json.loads((dst_omni / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert any(k.startswith("omni_cortex.vision_proj.weight") for k in idx_omni["weight_map"])
    assert any(k.startswith("voice_identity.speaker_emb.weight") for k in idx_omni["weight_map"])
    cfg_omni = json.loads((dst_omni / "config.json").read_text(encoding="utf-8"))
    assert cfg_omni["helix_moe_compression"]["omni_release_ready"] is True
    assert cfg_omni["helix_moe_compression"]["compress_mode"] == "omni"

    # C. Fail-closed `--max-cold-bpw` breach writes ZERO shards/manifests & exits 2
    dst_fail_bpw = tmp_path / "dst_fail_bpw"
    rc_fail = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_fail_bpw),
        "--stack-all",
        "--top-m-hero", "0",
        "--top-m-warm", "0",
        "--max-cold-bpw", "0.05",
    ])
    assert rc_fail == 2
    assert list(dst_fail_bpw.glob("*.safetensors")) == []
    assert not (dst_fail_bpw / "helix_compression_manifest.json").exists()

    # D. `--resume` rejects `llm <-> omni` mode drift and `--codec` drift fail-closed!
    with pytest.raises(ValueError, match="compression settings changed"):
        scm.compress_hf_model_streaming(
            src, dst_llm,
            stack_all=True, compress_mode="omni", top_m_hero=0, top_m_warm=0,
            max_cold_bpw=0.30, min_cold_cosine=0.960, min_layer_output_cosine=0.960,
            resume=True, verbose=False,
        )
    with pytest.raises(ValueError, match="compression settings changed"):
        scm.compress_hf_model_streaming(
            src, dst_llm,
            codec="e8_tans_ldlq", compress_mode="llm", top_m_hero=0, top_m_warm=0,
            resume=True, verbose=False,
        )


def test_14_device_resolution_auto_cpu_cuda_passthrough_and_hero_svd_rank_32(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `--device auto|cpu|cuda` resolution, fail-closed CUDA error, passthrough, `--resume` invariance & rank-32 Hero."""
    # A. Device resolution contract when CUDA is unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert scm.resolve_compression_device("auto") == torch.device("cpu")
    assert scm.resolve_compression_device("cpu") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        scm.resolve_compression_device("cuda")
    with pytest.raises(ValueError, match="Unsupported device"):
        scm.resolve_compression_device("tpu")

    # B. Device resolution & empty_cache cleanup contract when CUDA is reported available (mocked — zero GPU touch!)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert scm.resolve_compression_device("auto") == torch.device("cuda")
    assert scm.resolve_compression_device("cpu") == torch.device("cpu")
    assert scm.resolve_compression_device("cuda") == torch.device("cuda")
    assert scm.resolve_compression_device("cuda:0") == torch.device("cuda:0")
    with pytest.raises(ValueError, match="CUDA device index"):
        scm.resolve_compression_device("cuda:2")

    empty_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))
    scm._cleanup_device_cache(torch.device("cpu"))
    assert empty_calls == []
    scm._cleanup_device_cache(torch.device("cuda"))
    assert len(empty_calls) == 1

    # Verify recursive `_offload_to_cpu` preserves nested dataclass/dict/tuple/list structure cleanly
    sample_t = torch.zeros((4, 4), dtype=torch.float32)
    sample_nested = {"a": [sample_t], "b": (sample_t, 7)}
    assert scm._offload_to_cpu(sample_nested) is sample_nested

    # Restore CPU-only availability for real end-to-end execution
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    src = tmp_path / "src_dev_test"
    _make_sharded_per_expert_hf_checkpoint(
        src, n_moe_layers=1, include_dense_prefix=False, e_cnt=12, d_model=64, h_inter=128, seed=2026,
    )

    # C. CLI `--device cuda` fails closed cleanly (exit 2, zero shards) when CUDA is unavailable
    dst_cuda_fail = tmp_path / "dst_cuda_fail"
    rc_cuda_fail = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_cuda_fail),
        "--device", "cuda",
    ])
    err_txt = capsys.readouterr().err
    assert rc_cuda_fail == 2
    assert "ERROR (device):" in err_txt
    assert not dst_cuda_fail.exists()

    # D. End-to-end `--device auto` fallback + `--codec e8_tans_ldlq` + `--hero-svd-rank 32` + device passthrough check
    seen_devices: list[torch.device] = []
    orig_single_layer = scm._compress_single_layer_streaming

    def _spy_single_layer(*args: Any, **kwargs: Any) -> Any:
        seen_devices.append(scm.resolve_compression_device(kwargs.get("device", "cpu")))
        return orig_single_layer(*args, **kwargs)

    monkeypatch.setattr(scm, "_compress_single_layer_streaming", _spy_single_layer)

    dst_auto = tmp_path / "dst_auto_e8_r32"
    rc_auto = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_auto),
        "--device", "auto",
        "--codec", "e8_tans_ldlq",
        "--hero-svd-rank", "32",
        "--top-m-hero", "2",
        "--top-m-warm", "0",
        "--cold-shared-rank", "8",
        "--min-hero-cosine", "0.9990",
        "--min-cold-cosine", "0.950",
        "--min-layer-output-cosine", "0.960",
        "--json",
    ])
    assert rc_auto == 0
    m_auto = json.loads(capsys.readouterr().out)
    assert seen_devices == [torch.device("cpu")]
    assert m_auto["device_requested"] == "auto"
    assert m_auto["device_resolved"] == "cpu"
    assert m_auto["config"]["hero_svd_rank"] == 32
    assert m_auto["layers"][0]["device"] == "cpu"
    assert m_auto["min_hero_cosine"] >= 0.9990
    assert scm.verify_compressed_checkpoint(dst_auto)["ok"] is True
    cfg_auto = json.loads((dst_auto / "config.json").read_text(encoding="utf-8"))
    assert cfg_auto["helix_moe_compression"]["hero_svd_rank"] == 32

    # E. `--resume` is device-invariant (switching `--device auto` -> `--device cpu` reuses verified shards!)
    rc_resume = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_auto),
        "--device", "cpu",
        "--codec", "e8_tans_ldlq",
        "--hero-svd-rank", "32",
        "--top-m-hero", "2",
        "--top-m-warm", "0",
        "--cold-shared-rank", "8",
        "--min-hero-cosine", "0.9990",
        "--min-cold-cosine", "0.950",
        "--min-layer-output-cosine", "0.960",
        "--resume",
        "--json",
    ])
    assert rc_resume == 0
    m_res = json.loads(capsys.readouterr().out)
    assert m_res["layers_resumed"] == [0]
    assert m_res["layers_compressed_this_run"] == []
    assert m_res["device_requested"] == "cpu"
    assert m_res["device_resolved"] == "cpu"

    # F. End-to-end `--device cpu --stack-all --hero-svd-rank 32` verifies cross_expert_motif + rank-32 Hero + embeddings
    monkeypatch.setattr(scm, "_compress_single_layer_streaming", orig_single_layer)
    dst_stack = tmp_path / "dst_cpu_stack_r32"
    rc_stack = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_stack),
        "--device", "cpu",
        "--stack-all",
        "--hero-svd-rank", "32",
        "--top-m-hero", "2",
        "--top-m-warm", "0",
        "--min-hero-cosine", "0.990",
        "--min-cold-cosine", "0.900",
        "--min-layer-output-cosine", "0.930",
        "--json",
    ])
    assert rc_stack == 0
    m_stack = json.loads(capsys.readouterr().out)
    assert m_stack["device_requested"] == "cpu"
    assert m_stack["device_resolved"] == "cpu"
    assert m_stack["stack_all"] is True
    assert m_stack["cold_codec"] == "cross_expert_motif"
    assert m_stack["config"]["hero_svd_rank"] == 32
    assert scm.verify_compressed_checkpoint(dst_stack)["ok"] is True


def test_15_batched_cached_ldlq_cold_group_single_ldl_and_exact_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify StreamingCrossExpertE8TANSLDLQCompressor computes Block-8 LDL ONCE per projection & preserves exact parity."""
    import qwen_learning.quality_boost_compression as qbc

    torch.manual_seed(202615)
    e_cnt, m_rows, n_cols = 12, 32, 64
    base_w = torch.randn(m_rows, n_cols) * 0.08
    u_true = torch.randn(m_rows, 4) * 0.04
    v_true = torch.randn(n_cols, 4) * 0.04
    experts = {
        eid: base_w + (u_true * torch.randn(1, 4)) @ v_true.T + torch.randn(m_rows, n_cols) * 0.015
        for eid in range(e_cnt)
    }
    x_cal = (torch.randn(96, 8) @ torch.randn(8, n_cols)) * 0.5 + torch.randn(96, n_cols) * 0.1

    for e8_mode, core_mode in (("e8_1p6bit", "diagonal"), ("e8_1bit", "tucker")):
        ldl_calls = 0
        orig_ldl = qbc._block8_unit_ldl_from_hessian

        def _spy_ldl(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal ldl_calls
            ldl_calls += 1
            return orig_ldl(*args, **kwargs)

        monkeypatch.setattr(qbc, "_block8_unit_ldl_from_hessian", _spy_ldl)
        grp = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
            list(range(e_cnt)),
            lambda eid: experts[eid],
            shared_rank=4,
            core_mode=core_mode,
            e8_mode=e8_mode,
            activations=x_cal,
            seed=2026,
            device="cpu",
        )
        monkeypatch.undo()

        # Exactly ONE Block-8 LDL factorization for all 12 experts (NOT 12x!)
        assert ldl_calls == 1, f"{e8_mode}/{core_mode}: expected 1 LDL call for {e_cnt} experts, got {ldl_calls}"
        assert grp.mean_weight_cosine > 0.96
        assert grp.mean_activation_output_cosine > 0.96

        # Verify fast return_reconstructed matches exact tANS+E8 reconstruct_expert & zero aliased col_scales!
        col_ptrs = {
            pe.residual_tans_e8.e8_template.col_scales_fp16.data_ptr()
            for pe in grp.experts.values()
            if pe.residual_tans_e8.e8_template.col_scales_fp16 is not None
        }
        assert len(col_ptrs) == e_cnt, "Each packed expert must own unaliased col_scales storage for safetensors"
        for eid in (0, 5, e_cnt - 1):
            w_rec = scm.StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(grp, eid)
            w_cos_check = scm._cosine_flat(w_rec, experts[eid])
            assert abs(w_cos_check - grp.experts[eid].weight_cosine) < 1e-4


def test_16_ple_ngram_zero_svd_e8_tans_mtp_isolation_and_bounded_rank_polish(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Path 2 Polish: 0-SVD streaming PLE E8+tANS, mtp/visual isolation, bounded Hero/Warm rank & --cold-e8-mode."""
    from safetensors.torch import load_file, save_file
    from qwen_learning.vocab_ple_compressor import dequantize_cold_rows_e8_tans, lookup_cold_rows_e8_tans

    src = tmp_path / "src_qwen4_ple_mtp"
    _make_sharded_per_expert_hf_checkpoint(
        src, n_moe_layers=2, include_dense_prefix=False, e_cnt=12, d_model=48, h_inter=48, seed=202616,
    )

    # Inject realistic Qwen4-35B-A3B extras: Layer 1 PLE N-gram shards + mtp.layers.0 + model.visual + narrow proj
    g = torch.Generator().manual_seed(202616)
    ple_shard0 = (torch.randn((512, 64), generator=g) * 0.05).to(torch.bfloat16)
    ple_shard1 = (torch.randn((512, 64), generator=g) * 0.05).to(torch.bfloat16)
    extras: dict[str, torch.Tensor] = {
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": ple_shard0,
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": ple_shard1,
        "model.layers.1.ple.key_proj.weight": (torch.randn((48, 48), generator=g) * 0.06).to(torch.bfloat16),
        "model.layers.0.linear_attn.in_proj_a.weight": (torch.randn((16, 48), generator=g) * 0.06).to(torch.bfloat16),
        "mtp.layers.0.self_attn.q_proj.weight": (torch.randn((48, 48), generator=g) * 0.06).to(torch.bfloat16),
        "mtp.layers.0.mlp.experts.down_proj": (torch.randn((12, 48, 48), generator=g) * 0.06).to(torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.weight": (torch.randn((48, 48), generator=g) * 0.06).to(torch.bfloat16),
    }
    extra_shard = "model-extra-ple-mtp.safetensors"
    save_file(extras, str(src / extra_shard))
    idx_path = src / "model.safetensors.index.json"
    idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
    for k in extras:
        idx_obj["weight_map"][k] = extra_shard
    idx_path.write_text(json.dumps(idx_obj, indent=2, sort_keys=True), encoding="utf-8")

    # 1. Layer discovery routes PLE shards & mtp/visual OUT of transformer layers (keeping ple.key_proj in Layer 1!)
    with scm.StreamingCheckpointStore(src) as store:
        layouts, global_keys = scm._discover_checkpoint_layers(store)
        assert len(layouts) == 2
        assert "model.layers.1.ple.key_proj.weight" in layouts[1].backbone_keys
        assert "model.layers.0.linear_attn.in_proj_a.weight" in layouts[0].backbone_keys
        for lay in layouts:
            assert not any("ngram_embedding" in k or k.startswith("mtp.") or k.startswith("model.visual.") for k in lay.backbone_keys)
            assert not any("ngram_embedding" in k or k.startswith("mtp.") or k.startswith("model.visual.") for k in lay.passthrough_keys)
        assert "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight" in global_keys
        assert "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight" in global_keys
        assert "mtp.layers.0.self_attn.q_proj.weight" in global_keys
        assert "mtp.layers.0.mlp.experts.down_proj" in global_keys
        assert "model.visual.blocks.0.attn.qkv.weight" in global_keys

    # 2. `--compress-mode llm --codec e8_tans_ldlq --cold-e8-mode e8_1bit`: strips mtp/visual, compresses PLE 0-SVD E8+tANS!
    dst_llm = tmp_path / "dst_ple_llm_e8_1bit"
    rc = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_llm),
        "--device", "cpu",
        "--codec", "e8_tans_ldlq",
        "--cold-e8-mode", "e8_1bit",
        "--ple-target-bpw", "0.65",
        "--compress-mode", "llm",
        "--hero-svd-rank", "32",
        "--top-m-hero", "2",
        "--top-m-warm", "2",
        "--cold-shared-rank", "4",
        "--min-hero-cosine", "0.990",
        "--min-warm-cosine", "0.960",
        "--min-cold-cosine", "0.900",
        "--min-layer-output-cosine", "0.930",
        "--json",
    ])
    assert rc == 0
    m_llm = json.loads(capsys.readouterr().out)
    assert scm.verify_compressed_checkpoint(dst_llm)["ok"] is True
    assert m_llm["config"]["cold_e8_mode"] == "e8_1bit"
    assert m_llm["config"]["ple_target_bpw"] == 0.65
    # mtp.* & model.visual.* stripped cleanly in llm mode!
    assert "mtp.layers.0.self_attn.q_proj.weight" in m_llm["stripped_omni_keys"]
    assert "mtp.layers.0.mlp.experts.down_proj" in m_llm["stripped_omni_keys"]
    assert "model.visual.blocks.0.attn.qkv.weight" in m_llm["stripped_omni_keys"]

    out_idx = json.loads((dst_llm / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = out_idx["weight_map"]
    assert not any(k.startswith("mtp.") or k.startswith("model.visual.") for k in wmap)

    # Verify PLE shards compressed as `ple_e8_tans` (~0.65-0.90 b/w!) and support exact Wave 8C O(1) lookup!
    global_shards = [s for s in m_llm["shards"] if s["kind"] == "global"]
    assert len(global_shards) >= 1
    found_ple = 0
    for gs in global_shards:
        g_path = dst_llm / gs["shard_file"]
        with scm._PreadSafetensorsFile(g_path) as pf:
            gspec = json.loads(pf.metadata()["helix_global_spec"])
        gtensors = load_file(str(g_path))
        for pkey, pmeta in gspec["compressed"].items():
            if pmeta.get("kind") == "ple_e8_tans":
                found_ple += 1
                assert pmeta["effective_bits_per_weight"] < 1.05
                ple_pkg = scm._unpack_ple_e8_tans_from_dict(gtensors, f"{pkey}.__helix_ple_e8_tans", pmeta)
                full_rec = dequantize_cold_rows_e8_tans(ple_pkg, backend="cpu")
                q_ids = torch.tensor([0, 17, 255, 511], dtype=torch.long)
                sub_rec, _ = lookup_cold_rows_e8_tans(ple_pkg, q_ids)
                assert float((sub_rec - full_rec[q_ids]).abs().max().item()) == 0.0
    assert found_ple == 2

    # 3. Narrow projection bounded start-rank check (16x64 never escalates above min_dim//2 = 8!)
    w_narrow = torch.randn((16, 64), generator=g) * 0.06
    comp = scm.StreamingZeroLossMoECompressor(hero_svd_rank=32, min_hero_cosine=0.990, auto_escalate=True)
    pkg_n = scm._compress_hero_matrix_bounded(comp, w_narrow, None, seed=2026)
    assert pkg_n.svd_rank <= 8, f"Expected narrow 16x64 rank <= 8, got {pkg_n.svd_rank}"
    assert pkg_n.activation_output_cosine >= 0.990

    # 3b. LLM-scale (>=256) Warm E8 uses 0-extra-bit LDLQ + reusable Hessian context + bounded rank!
    w_warm_1 = (
        torch.randn((256, 24), generator=g) @ torch.randn((24, 512), generator=g) * 0.03
        + torch.randn((256, 512), generator=g) * 0.015
    )
    w_warm_2 = (
        torch.randn((256, 24), generator=g) @ torch.randn((24, 512), generator=g) * 0.03
        + torch.randn((256, 512), generator=g) * 0.015
    )
    x_warm = torch.randn((64, 512), generator=g)
    pkg_w1, w_w1, o_w1, h_ctx1 = scm._compress_warm_e8_matrix(
        w_warm_1, x_warm, mode="e8_2bit", tower_rank=16, min_cosine=0.990, auto_escalate=True, seed=2026,
    )
    assert h_ctx1 is not None, "Expected LLM-scale Warm E8 to build reusable LDLQHessianContext"
    assert pkg_w1.tower_rank <= 64 and o_w1 >= 0.990 and w_w1 >= 0.960
    pkg_w2, w_w2, o_w2, h_ctx2 = scm._compress_warm_e8_matrix(
        w_warm_2, x_warm, mode="e8_2bit", tower_rank=16, min_cosine=0.990, auto_escalate=True, seed=2027,
        hessian_ctx=h_ctx1,
    )
    assert h_ctx2 is h_ctx1, "Expected sibling Warm expert to reuse shared LDLQHessianContext"
    assert pkg_w2.tower_rank <= 64 and o_w2 >= 0.990 and w_w2 >= 0.960

    # 4. `--resume` rejects `--cold-e8-mode` drift fail-closed, and invalid params fail closed!
    with pytest.raises(ValueError, match="compression settings changed"):
        scm.compress_hf_model_streaming(
            src, dst_llm,
            codec="e8_tans_ldlq", cold_e8_mode="e8_1p6bit", ple_target_bpw=0.65,
            compress_mode="llm", hero_svd_rank=32, top_m_hero=2, top_m_warm=2,
            cold_shared_rank=4, min_hero_cosine=0.990, min_warm_cosine=0.960,
            min_cold_cosine=0.900, min_layer_output_cosine=0.930, resume=True, verbose=False,
        )
    with pytest.raises(ValueError, match="ple_target_bpw"):
        scm.compress_hf_model_streaming(src, tmp_path / "bad_ple", ple_target_bpw=0.10, verbose=False)
    with pytest.raises(ValueError, match="cold_e8_mode"):
        scm.compress_hf_model_streaming(src, tmp_path / "bad_mode", cold_e8_mode="bogus", verbose=False)
