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
    CompressionGateError,
    EntropyAdaptiveMoERouter,
    _cosine_flat,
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
