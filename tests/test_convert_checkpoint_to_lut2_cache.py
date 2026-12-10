"""Wave 40A Test Suite: Streaming `.hlx_lut2` Cold-MoE Cache Converter CLI.

Covers:
  1. Hygiene & lazy imports: strict LF (`CR=0`), trailing newline, valid AST,
     zero unregistered settings tokens, zero top-level `torch`/`triton`/`numpy`,
     and fresh subprocess import + `--help` + `--verify-only` zero-leak proofs.
  2. Production CLI flags & `--help`: clean formatting with zero unescaped
     percent signs, exit code 0, default values, and argument validation.
  3. Synthetic 2-layer compressed Qwen4-E8 checkpoint (layer 0 `PackedColdE8MoEGroup`,
     layer 1 `PackedColdTANSE8MoEGroup`) converted end-to-end on CPU
     (`CUDA_VISIBLE_DEVICES=""`), verifying atomic `.hlx_lut2` creation, zero
     lingering temp files, and Wave 39-WIRE `LUT2LayerCacheStore` +
     `Qwen4CompressedE8Experts.attach_cold_lut2_layer(...)` live hot-dispatch
     with 0 degraded experts (`oos_cos >= 0.992`).
  4. Layer slicing (`--start-layer` / `--max-layers`) and crash-safe `--resume`
     skipping already SHA-256 verified layers untouched (zero `torch` import on
     full-cache resume).
  5. `--verify-only` audit printing exact VRAM saved & effective TB/s summary,
     and fail-closed 1-byte tamper rejection on both payload and header.
  6. Dual silicon profiles (`rtx5090_sm120a` & `dgx_spark_sm121a_lut2_ultra_bw`)
     and path-traversal rejection.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "convert_checkpoint_to_lut2_cache.py"
TEST_PATH = Path(__file__).resolve()


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _run_cli(args: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _make_correlated_expert(rng: Any, i_dim: int, h_dim: int, *, rank: int = 4) -> tuple[Any, Any, Any]:
    """Generate a smooth correlated Cold MoE expert that quantizes cleanly at 2.06 bpw."""
    import numpy as np

    def _mat(rows: int, cols: int) -> Any:
        u = rng.standard_normal((rows, rank)).astype(np.float32)
        v_half = rng.standard_normal((rank, cols // 2)).astype(np.float32)
        v = np.empty((rank, cols), dtype=np.float32)
        v[:, 0::2] = v_half
        v[:, 1::2] = 0.99 * v_half + 0.01 * rng.standard_normal((rank, cols // 2)).astype(np.float32)
        decay = (1.0 / (1.0 + 0.6 * np.arange(rank, dtype=np.float32)))[None, :]
        w = (u * decay) @ v
        w /= max(1e-6, float(np.std(w)))
        return (w * 0.04).astype(np.float32)

    return _mat(i_dim, h_dim), _mat(h_dim, i_dim), _mat(i_dim, h_dim)


def _build_synthetic_2layer_qwen4_e8_checkpoint(ckpt_dir: Path) -> dict[str, Any]:
    """Build a realistic 2-layer compressed Qwen4-E8 checkpoint directory on CPU.

    Layer 0 uses `PackedColdE8MoEGroup` (`cold_shared_basis_e8`), and Layer 1 uses
    `PackedColdTANSE8MoEGroup` (`cold_shared_basis_e8_tans_ldlq`), serialized via
    `scripts.stream_compress_hf_model.serialize_compressed_layer` with a canonical
    `helix_compression_manifest.json` matching `qwen4_e8_native_runtime.py`.
    """
    import numpy as np
    import torch
    from safetensors.torch import save_file

    from qwen_learning.adaptive_moe_efficiency import ActivationWeightedHessianSVDTower
    from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
    from scripts import stream_compress_hf_model as scm

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    num_layers = 2
    num_experts = 6
    hidden_dim = 64
    inter_dim = 32
    hero_ids = [0]
    warm_ids = [1]
    cold_ids = [2, 3, 4, 5]

    rng = np.random.default_rng(4040)
    shard_records: list[dict[str, Any]] = []
    weight_map: dict[str, str] = {}

    for layer_idx in range(num_layers):
        layer_prefix = f"model.layers.{layer_idx}"
        router_key = f"{layer_prefix}.mlp.gate.weight"
        router_bf16 = torch.from_numpy(
            (rng.standard_normal((num_experts, hidden_dim)) * 0.02).astype(np.float32)
        ).to(torch.bfloat16)

        # Build hero, warm, and cold expert banks (cold includes correlated + isotropic experts)
        up_bank: dict[int, torch.Tensor] = {}
        dn_bank: dict[int, torch.Tensor] = {}
        gt_bank: dict[int, torch.Tensor] = {}
        for eid in range(num_experts):
            if eid == cold_ids[-1]:
                # Full-rank isotropic expert exercises fail-closed Stage-1 -> Stage-2 / Warm FP8 escalation!
                wu = (rng.standard_normal((inter_dim, hidden_dim)) * 0.04).astype(np.float32)
                wd = (rng.standard_normal((hidden_dim, inter_dim)) * 0.04).astype(np.float32)
                wg = (rng.standard_normal((inter_dim, hidden_dim)) * 0.04).astype(np.float32)
            else:
                wu, wd, wg = _make_correlated_expert(rng, inter_dim, hidden_dim, rank=4)
            up_bank[eid] = torch.from_numpy(wu)
            dn_bank[eid] = torch.from_numpy(wd)
            gt_bank[eid] = torch.from_numpy(wg)

        x_cal = torch.from_numpy(rng.standard_normal((32, hidden_dim)).astype(np.float32))
        h_cal = torch.from_numpy(rng.standard_normal((32, inter_dim)).astype(np.float32))

        hero_up = {
            eid: ActivationWeightedHessianSVDTower.compress(up_bank[eid], activations=x_cal, svd_rank=4, seed=400 + eid)
            for eid in hero_ids
        }
        hero_dn = {
            eid: ActivationWeightedHessianSVDTower.compress(dn_bank[eid], activations=h_cal, svd_rank=4, seed=410 + eid)
            for eid in hero_ids
        }
        hero_gt = {
            eid: ActivationWeightedHessianSVDTower.compress(gt_bank[eid], activations=x_cal, svd_rank=4, seed=420 + eid)
            for eid in hero_ids
        }

        warm_up = {
            eid: ActivationWeightedE8Compressor.compress(up_bank[eid], mode="e8_2bit", use_hadamard=True, seed=500 + eid)
            for eid in warm_ids
        }
        warm_dn = {
            eid: ActivationWeightedE8Compressor.compress(dn_bank[eid], mode="e8_2bit", use_hadamard=True, seed=510 + eid)
            for eid in warm_ids
        }
        warm_gt = {
            eid: ActivationWeightedE8Compressor.compress(gt_bank[eid], mode="e8_2bit", use_hadamard=True, seed=520 + eid)
            for eid in warm_ids
        }

        if layer_idx == 0:
            cold_codec = "e8_2bit"
            cold_e8_up = scm.StreamingCrossExpertE8Compressor.compress_experts(
                cold_ids,
                lambda e, m=up_bank: m[e],
                e8_mode="e8_2bit",
                shared_rank=4,
                activations=x_cal,
                seed=600 + layer_idx,
            )
            cold_e8_dn = scm.StreamingCrossExpertE8Compressor.compress_experts(
                cold_ids,
                lambda e, m=dn_bank: m[e],
                e8_mode="e8_2bit",
                shared_rank=4,
                activations=h_cal,
                seed=610 + layer_idx,
            )
            cold_e8_gt = scm.StreamingCrossExpertE8Compressor.compress_experts(
                cold_ids,
                lambda e, m=gt_bank: m[e],
                e8_mode="e8_2bit",
                shared_rank=4,
                activations=x_cal,
                seed=620 + layer_idx,
            )
        else:
            cold_codec = "e8_tans_ldlq"
            cold_e8_up = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                cold_ids,
                lambda e, m=up_bank: m[e],
                e8_mode="e8_1p6bit",
                shared_rank=4,
                activations=x_cal,
                turbo_codec=False,
                device="cpu",
                seed=700 + layer_idx,
            )
            cold_e8_dn = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                cold_ids,
                lambda e, m=dn_bank: m[e],
                e8_mode="e8_1p6bit",
                shared_rank=4,
                activations=h_cal,
                turbo_codec=False,
                device="cpu",
                seed=710 + layer_idx,
            )
            cold_e8_gt = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                cold_ids,
                lambda e, m=gt_bank: m[e],
                e8_mode="e8_1p6bit",
                shared_rank=4,
                activations=x_cal,
                turbo_codec=False,
                device="cpu",
                seed=720 + layer_idx,
            )

        hybrid_layer = scm.HybridE8CompressedMoELayer(
            layer_idx=layer_idx,
            num_experts=num_experts,
            hero_expert_ids=hero_ids,
            warm_expert_ids=warm_ids,
            cold_expert_ids=cold_ids,
            warm_codec="e8_2bit",
            cold_codec=cold_codec,
            stack_shared_basis=True,
            router_gate_bf16=router_bf16,
            backbone_packed={},
            hero_up=hero_up,
            hero_down=hero_dn,
            hero_gate=hero_gt,
            warm_up=warm_up,
            warm_down=warm_dn,
            warm_gate=warm_gt,
            cold_up=None,
            cold_down=None,
            cold_gate=None,
            cold_e8_up=cold_e8_up,
            cold_e8_down=cold_e8_dn,
            cold_e8_gate=cold_e8_gt,
            layer_report={"layer_idx": layer_idx, "layer_kind": "moe"},
        )

        passthrough = {
            f"{layer_prefix}.input_layernorm.weight": torch.ones((hidden_dim,), dtype=torch.bfloat16),
        }
        tensors_out, spec = scm.serialize_compressed_layer(
            hybrid_layer,
            layer_prefix=layer_prefix,
            router_key=router_key,
            passthrough_tensors=passthrough,
            layer_kind="moe",
        )
        shard_name = f"model-{layer_idx + 1:05d}-of-{num_layers:05d}.safetensors"
        shard_path = ckpt_dir / shard_name
        meta_out = {
            "format": scm.INDEX_FORMAT,
            "helix_layer_spec": json.dumps(spec, separators=(",", ":"), ensure_ascii=False),
        }
        save_file(tensors_out, str(shard_path), metadata=meta_out)
        shard_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
        for tk in tensors_out.keys():
            weight_map[tk] = shard_name
        shard_records.append({
            "shard_file": shard_name,
            "kind": "layer",
            "layer_idx": layer_idx,
            "bytes": shard_path.stat().st_size,
            "sha256": shard_sha,
            "tensor_count": len(tensors_out),
            "resumed": False,
        })

    (ckpt_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen4_moe",
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_dim,
            "moe_intermediate_size": inter_dim,
            "num_experts": num_experts,
        }, indent=2),
        encoding="utf-8",
    )
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": scm.INDEX_FORMAT}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "schema": scm.INDEX_FORMAT,
        "num_layers": num_layers,
        "shards": shard_records,
        "gate_passed": True,
    }
    (ckpt_dir / "helix_compression_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return {
        "num_layers": num_layers,
        "num_experts": num_experts,
        "hidden_dim": hidden_dim,
        "inter_dim": inter_dim,
        "cold_ids": cold_ids,
    }


def test_01_hygiene_strict_lf_no_unregistered_tokens_and_lazy_imports() -> None:
    """Verify strict LF (`CR=0`), valid AST, 0 unregistered env tokens, and lazy `torch`/`triton` imports."""
    for path in (SCRIPT_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR found in {path.name}"
        assert raw.endswith(b"\n"), f"Missing trailing newline in {path.name}"
        ast.parse(raw.decode("utf-8"), filename=str(path))

    script_text = SCRIPT_PATH.read_text(encoding="utf-8")
    env_tokens = re.findall(r"HELIX_[A-Z0-9_]+", script_text)
    assert env_tokens == [], f"Unexpected HELIX_* tokens in script: {env_tokens}"

    tree = ast.parse(script_text, filename=str(SCRIPT_PATH))
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    for forbidden in ("torch", "triton", "numpy", "safetensors"):
        assert forbidden not in top_imports, f"Eager top-level import detected: {forbidden}"

    code = (
        "import sys; "
        "import scripts.convert_checkpoint_to_lut2_cache as m; "
        "leaked = [k for k in ('torch', 'triton', 'numpy', 'safetensors') if k in sys.modules]; "
        "assert not leaked, f'Leaked heavy modules: {leaked}'; "
        "print('LAZY_OK', m.VERSION)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Fresh subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "LAZY_OK" in proc.stdout


def test_02_cli_help_zero_percent_errors_and_arg_validation() -> None:
    """Verify `--help` exits 0 with zero unescaped percent signs and validates required CLI flags."""
    from scripts import convert_checkpoint_to_lut2_cache as cli

    parser = cli.build_arg_parser()
    help_txt = parser.format_help()
    for flag in (
        "--model-dir",
        "--profile",
        "--device",
        "--min-oos-cos",
        "--batch-size",
        "--cal-tokens",
        "--start-layer",
        "--max-layers",
        "--resume",
        "--verify-only",
        "--json",
    ):
        assert flag in help_txt, f"Missing {flag} in --help output"
    assert "rtx5090_sm120a" in help_txt
    assert "dgx_spark_sm121a_lut2_ultra_bw" in help_txt

    args = parser.parse_args(["--model-dir", "/tmp/fake_ckpt"])
    assert args.profile == "rtx5090_sm120a"
    assert args.device == "auto"
    assert args.min_oos_cos == pytest.approx(0.992)
    assert args.batch_size == 32
    assert args.cal_tokens == 128
    assert args.start_layer == 0
    assert args.max_layers is None
    assert args.resume is False
    assert args.verify_only is False
    assert args.json is False

    # Live subprocess `--help` MUST exit 0 cleanly
    proc_help = _run_cli(["--help"])
    assert proc_help.returncode == 0, f"--help failed: {proc_help.stderr}"
    assert "--verify-only" in proc_help.stdout
    assert "--min-oos-cos" in proc_help.stdout

    # Invalid arguments MUST fail cleanly with non-zero exit code
    for bad_argv in (
        ["--model-dir", "/tmp/x", "--min-oos-cos", "1.5"],
        ["--model-dir", "/tmp/x", "--batch-size", "0"],
        ["--model-dir", "/tmp/x", "--cal-tokens", "4"],
        ["--model-dir", "/tmp/x", "--start-layer", "-1"],
        ["--model-dir", "/tmp/x", "--max-layers", "0"],
    ):
        bad_proc = _run_cli(bad_argv)
        assert bad_proc.returncode != 0, f"Expected failure for {bad_argv}"


def test_03_end_to_end_cpu_conversion_resume_tamper_verify_and_wave39_load(tmp_path: Path) -> None:
    """Full end-to-end proof on a 2-layer compressed Qwen4-E8 checkpoint on CPU (`CUDA_VISIBLE_DEVICES=\"\"`)."""
    import numpy as np
    import torch

    from qwen_learning.blackwell_lut2_moe_hotconverter import LUT2LayerCacheStore
    from qwen_learning.blackwell_lut_tensorcore_gemm import BlackwellLUTTensorCoreEngine
    from qwen_learning.qwen4_e8_native_runtime import _build_nn_classes
    from scripts import stream_compress_hf_model as scm

    ckpt_dir = tmp_path / "qwen4_e8_2layer"
    meta = _build_synthetic_2layer_qwen4_e8_checkpoint(ckpt_dir)
    cache_dir = ckpt_dir / "lut2_cache" / "rtx5090_sm120a"

    # 1. Layer-sliced conversion (`--start-layer 0 --max-layers 1`) -> converts ONLY layer 0
    p_slice = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--device", "cpu",
        "--min-oos-cos", "0.992",
        "--batch-size", "2",
        "--cal-tokens", "64",
        "--start-layer", "0",
        "--max-layers", "1",
        "--json",
    ])
    assert p_slice.returncode == 0, f"Layer-0 slice failed:\nstdout={p_slice.stdout}\nstderr={p_slice.stderr}"
    rep_slice = json.loads(p_slice.stdout)
    assert rep_slice["ok"] is True
    assert rep_slice["layers_converted"] == 1
    assert rep_slice["layers_resumed"] == 0
    assert rep_slice["summary"]["degraded_experts"] == 0
    assert rep_slice["summary"]["min_oos_cos"] >= 0.992
    l0_path = cache_dir / "layer_00.hlx_lut2"
    l1_path = cache_dir / "layer_01.hlx_lut2"
    assert l0_path.is_file()
    assert not l1_path.exists()
    assert list(cache_dir.glob("*.tmp.*")) == []

    l0_mtime_before = l0_path.stat().st_mtime_ns
    l0_bytes_before = l0_path.read_bytes()

    # 2. `--resume` across all layers -> skips SHA-256 verified layer 0 untouched, converts layer 1!
    p_resume = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--device", "cpu",
        "--min-oos-cos", "0.992",
        "--batch-size", "2",
        "--cal-tokens", "64",
        "--resume",
        "--json",
    ])
    assert p_resume.returncode == 0, f"--resume failed:\nstdout={p_resume.stdout}\nstderr={p_resume.stderr}"
    rep_resume = json.loads(p_resume.stdout)
    assert rep_resume["ok"] is True
    assert rep_resume["layers_resumed"] == 1
    assert rep_resume["layers_converted"] == 1
    assert rep_resume["layers"][0]["status"] == "resumed_verified"
    assert rep_resume["layers"][1]["status"] == "converted"
    assert rep_resume["summary"]["degraded_experts"] == 0
    assert rep_resume["summary"]["all_experts_passed_iq_gate"] is True
    assert rep_resume["summary"]["min_oos_cos"] >= 0.992
    assert l0_path.stat().st_mtime_ns == l0_mtime_before
    assert l0_path.read_bytes() == l0_bytes_before
    assert l1_path.is_file()
    assert list(cache_dir.glob("*.tmp.*")) == []

    # 3. Second `--resume` skips ALL layers without even importing `torch` or `triton`!
    resume_lazy_code = (
        "import sys; "
        "from scripts.convert_checkpoint_to_lut2_cache import convert_checkpoint_to_lut2_cache; "
        f"rep = convert_checkpoint_to_lut2_cache({str(ckpt_dir)!r}, profile='rtx5090_sm120a', "
        "device='auto', min_oos_cos=0.992, batch_size=2, cal_tokens=64, resume=True, verbose=False); "
        "assert rep['ok'] and rep['layers_resumed'] == 2 and rep['layers_converted'] == 0; "
        "leaked = [k for k in ('torch', 'triton') if k in sys.modules]; "
        "assert not leaked, f'Resume skip leaked heavy modules: {leaked}'; "
        "print('RESUME_LAZY_OK')"
    )
    p_res_lazy = subprocess.run(
        [sys.executable, "-c", resume_lazy_code],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_res_lazy.returncode == 0, f"Resume lazy check failed:\n{p_res_lazy.stdout}\n{p_res_lazy.stderr}"
    assert "RESUME_LAZY_OK" in p_res_lazy.stdout

    # 4. Wave 39-WIRE `LUT2LayerCacheStore` loads BOTH shards with 0 degraded experts & live dispatch!
    store = LUT2LayerCacheStore(ckpt_dir, silicon_profile="rtx5090_sm120a")
    assert store.list_cached_layers() == [0, 1]
    nn_cls = _build_nn_classes()
    ExpertsCls = nn_cls["Qwen4CompressedE8Experts"]
    lut_eng = BlackwellLUTTensorCoreEngine(default_arch="sm_120a")

    for lidx in (0, 1):
        loaded = store.load_layer(lidx, verify_integrity=True)
        try:
            assert loaded.layer_idx == lidx
            assert loaded.cold_expert_ids == meta["cold_ids"]
            assert loaded.all_experts_passed_iq_gate() is True
            assert min(r.final_min_oos_cos for r in loaded.receipts.values()) >= 0.992
            degraded = sum(
                1 for r in loaded.receipts.values()
                if (not r.passed_iq_gate) or (r.final_min_oos_cos < 0.992)
            )
            assert degraded == 0

            # Attach onto live Wave 39-WIRE `Qwen4CompressedE8Experts` and verify hot-dispatch executes!
            shard_file = ckpt_dir / f"model-{lidx + 1:05d}-of-00002.safetensors"
            comp_layer, _, _ = scm.load_compressed_layer_from_shard(shard_file)
            em = ExpertsCls(
                comp_layer,
                device=torch.device("cpu"),
                compute_dtype=torch.float32,
                use_zero_sync_dispatch=False,
            )
            assert em.attach_cold_lut2_layer(loaded, lut_eng, device=torch.device("cpu")) is True
            x_probe = torch.from_numpy(
                np.random.default_rng(100 + lidx).standard_normal((1, meta["hidden_dim"])).astype(np.float32)
            )
            idx_probe = torch.tensor([[meta["cold_ids"][0], meta["cold_ids"][1]]], dtype=torch.long)
            w_probe = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
            y_out = em(x_probe, idx_probe, w_probe)
            assert tuple(y_out.shape) == (1, meta["hidden_dim"])
            assert bool(torch.isfinite(y_out).all().item())
            assert int(em.dispatch_stats["cold_lut2_hot_dispatch"]) == 2
        finally:
            loaded.close()

    # 5. `--verify-only` passes in human-readable & JSON modes (with exact VRAM saved + TB/s summary)
    p_ver_human = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--verify-only",
    ])
    assert p_ver_human.returncode == 0, f"--verify-only human failed:\n{p_ver_human.stdout}\n{p_ver_human.stderr}"
    assert "PASS" in p_ver_human.stdout
    assert "VRAM saved" in p_ver_human.stdout
    assert "TB/s" in p_ver_human.stdout

    p_ver_json = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--verify-only",
        "--json",
    ])
    assert p_ver_json.returncode == 0
    rep_ver = json.loads(p_ver_json.stdout)
    assert rep_ver["ok"] is True
    assert rep_ver["verified_layers"] == 2
    assert rep_ver["failed_layers"] == 0
    assert rep_ver["summary"]["degraded_experts"] == 0
    assert rep_ver["summary"]["total_cold_experts"] == 8
    assert rep_ver["summary"]["vram_saved_vs_bf16_gib"] > 0.0
    assert rep_ver["summary"]["effective_bf16_equiv_tb_s"] > 1.0

    # Verify `--verify-only` also keeps `torch`/`triton` strictly unimported
    verify_lazy_code = (
        "import sys; "
        "from scripts.convert_checkpoint_to_lut2_cache import verify_lut2_cache; "
        f"rep = verify_lut2_cache({str(ckpt_dir)!r}, profile='rtx5090_sm120a'); "
        "assert rep['ok'] and rep['verified_layers'] == 2; "
        "leaked = [k for k in ('torch', 'triton') if k in sys.modules]; "
        "assert not leaked, f'Verify-only leaked heavy modules: {leaked}'; "
        "print('VERIFY_LAZY_OK')"
    )
    p_ver_lazy = subprocess.run(
        [sys.executable, "-c", verify_lazy_code],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_ver_lazy.returncode == 0, f"Verify lazy check failed:\n{p_ver_lazy.stdout}\n{p_ver_lazy.stderr}"
    assert "VERIFY_LAZY_OK" in p_ver_lazy.stdout

    # 6. 1-byte tamper in binary payload of layer_01.hlx_lut2 -> `--verify-only` MUST fail closed!
    orig_l1 = bytearray(l1_path.read_bytes())
    tampered_l1 = bytearray(orig_l1)
    tampered_l1[-1] ^= 0x01  # flip 1 single bit in payload
    l1_path.write_bytes(bytes(tampered_l1))

    p_tamper_payload = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--verify-only",
        "--json",
    ])
    assert p_tamper_payload.returncode != 0
    rep_tp = json.loads(p_tamper_payload.stdout)
    assert rep_tp["ok"] is False
    assert rep_tp["verified_layers"] == 1
    assert rep_tp["failed_layers"] == 1
    assert rep_tp["layers"][1]["status"] == "corrupt"
    assert any("SHA-256" in err or "integrity" in err.lower() for err in rep_tp["errors"])

    # Also test 1-byte tamper in JSON header of layer_00.hlx_lut2 -> fail closed!
    orig_l0 = bytearray(l0_path.read_bytes())
    tampered_l0 = bytearray(orig_l0)
    tampered_l0[110] ^= 0x01  # inside JSON manifest header (after 104-byte fixed header)
    l0_path.write_bytes(bytes(tampered_l0))

    p_tamper_hdr = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--verify-only",
        "--json",
    ])
    assert p_tamper_hdr.returncode != 0
    rep_th = json.loads(p_tamper_hdr.stdout)
    assert rep_th["ok"] is False
    assert rep_th["verified_layers"] == 0
    assert rep_th["failed_layers"] == 2

    # Restore layer 0 and prove `--resume` heals tampered layer 1 atomically!
    l0_path.write_bytes(bytes(orig_l0))
    p_heal = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--device", "cpu",
        "--batch-size", "2",
        "--cal-tokens", "64",
        "--resume",
        "--json",
    ])
    assert p_heal.returncode == 0
    rep_heal = json.loads(p_heal.stdout)
    assert rep_heal["ok"] is True
    assert rep_heal["layers_resumed"] == 1
    assert rep_heal["layers_converted"] == 1

    p_ver_after_heal = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--verify-only",
        "--json",
    ])
    assert p_ver_after_heal.returncode == 0
    assert json.loads(p_ver_after_heal.stdout)["ok"] is True


def test_04_dgx_spark_profile_isolation_and_path_traversal_guard(tmp_path: Path) -> None:
    """Verify DGX Spark `sm_121a` profile conversion/audit and fail-closed path traversal rejection."""
    from scripts import convert_checkpoint_to_lut2_cache as cli

    ckpt_dir = tmp_path / "qwen4_spark_ckpt"
    _build_synthetic_2layer_qwen4_e8_checkpoint(ckpt_dir)

    p_spark = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "dgx_spark_sm121a_lut2_ultra_bw",
        "--device", "cpu",
        "--batch-size", "2",
        "--cal-tokens", "64",
        "--max-layers", "1",
        "--json",
    ])
    assert p_spark.returncode == 0, f"Spark convert failed:\n{p_spark.stdout}\n{p_spark.stderr}"
    rep_spark = json.loads(p_spark.stdout)
    assert rep_spark["ok"] is True
    assert rep_spark["silicon_profile"] == "dgx_spark_sm121a_lut2_ultra_bw"
    assert rep_spark["arch"] == "sm_121a"
    assert rep_spark["summary"]["vram_budget_gib"] == pytest.approx(100.0)
    assert (ckpt_dir / "lut2_cache" / "dgx_spark_sm121a_lut2_ultra_bw" / "layer_00.hlx_lut2").is_file()
    assert not (ckpt_dir / "lut2_cache" / "rtx5090_sm120a" / "layer_00.hlx_lut2").exists()

    p_ver_spark = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "dgx_spark_sm121a_lut2_ultra_bw",
        "--max-layers", "1",
        "--verify-only",
        "--json",
    ])
    assert p_ver_spark.returncode == 0
    rep_vs = json.loads(p_ver_spark.stdout)
    assert rep_vs["ok"] is True
    assert rep_vs["verified_layers"] == 1
    assert rep_vs["summary"]["effective_bf16_equiv_tb_s"] > 0.5

    # Path traversal guard MUST reject escaping or absolute shard paths fail-closed
    with pytest.raises(ValueError):
        cli._safe_resolve_under(ckpt_dir, "../outside.safetensors")
    with pytest.raises(ValueError):
        cli._safe_resolve_under(ckpt_dir, str((tmp_path / "abs.safetensors").resolve()))


def test_05_edge_cases_missing_shard_standalone_cache_dense_layer_and_failclosed_errors(
    tmp_path: Path,
) -> None:
    """Verify missing-shard audit failure, standalone cache audit, dense-layer skip, and error paths."""
    import shutil
    import torch
    from safetensors.torch import save_file

    from scripts import stream_compress_hf_model as scm

    ckpt_dir = tmp_path / "edge_ckpt"
    _build_synthetic_2layer_qwen4_e8_checkpoint(ckpt_dir)

    # 1. Convert ONLY layer 0, then run full `--verify-only` -> MUST fail closed on missing layer 1!
    p_conv0 = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--device", "cpu",
        "--batch-size", "2",
        "--cal-tokens", "64",
        "--max-layers", "1",
        "--json",
    ])
    assert p_conv0.returncode == 0

    p_missing = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--profile", "rtx5090_sm120a",
        "--verify-only",
        "--json",
    ])
    assert p_missing.returncode != 0
    rep_miss = json.loads(p_missing.stdout)
    assert rep_miss["ok"] is False
    assert rep_miss["verified_layers"] == 1
    assert rep_miss["failed_layers"] == 1
    assert rep_miss["layers"][1]["status"] == "missing"

    # 2. Standalone cache-only dir (no manifest / no safetensors) -> `--verify-only` audits via cache_dir_scan!
    standalone = tmp_path / "standalone_cache_only"
    standalone_prof = standalone / "lut2_cache" / "rtx5090_sm120a"
    standalone_prof.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ckpt_dir / "lut2_cache" / "rtx5090_sm120a" / "layer_00.hlx_lut2",
        standalone_prof / "layer_00.hlx_lut2",
    )
    p_standalone = _run_cli([
        "--model-dir", str(standalone),
        "--profile", "rtx5090_sm120a",
        "--verify-only",
        "--json",
    ])
    assert p_standalone.returncode == 0
    rep_sa = json.loads(p_standalone.stdout)
    assert rep_sa["ok"] is True
    assert rep_sa["audit_source"] == "cache_dir_scan"
    assert rep_sa["verified_layers"] == 1

    # 3. Manifest-less checkpoint dir with a dense (0 cold experts) layer 0 + MoE layer 1 via header_scan!
    dense_and_moe = tmp_path / "dense_plus_moe"
    dense_and_moe.mkdir(parents=True, exist_ok=True)
    dense_spec = {
        "schema": scm.INDEX_FORMAT,
        "layer_kind": "dense",
        "layer_idx": 0,
        "layer_prefix": "model.layers.0",
        "router_key": "",
        "num_experts": 0,
        "hero_expert_ids": [],
        "warm_expert_ids": [],
        "cold_expert_ids": [],
        "backbone": {},
        "hero_up": {},
        "hero_down": {},
        "hero_gate": {},
        "warm_up": {},
        "warm_down": {},
        "warm_gate": {},
        "cold_up": None,
        "cold_down": None,
        "cold_gate": None,
        "passthrough_keys": ["model.layers.0.input_layernorm.weight"],
        "layer_report": {"layer_idx": 0, "layer_kind": "dense"},
    }
    save_file(
        {"model.layers.0.input_layernorm.weight": torch.ones((64,), dtype=torch.bfloat16)},
        str(dense_and_moe / "model-00001-of-00002.safetensors"),
        metadata={"format": scm.INDEX_FORMAT, "helix_layer_spec": json.dumps(dense_spec)},
    )
    shutil.copy2(
        ckpt_dir / "model-00002-of-00002.safetensors",
        dense_and_moe / "model-00002-of-00002.safetensors",
    )
    p_dm = _run_cli([
        "--model-dir", str(dense_and_moe),
        "--profile", "rtx5090_sm120a",
        "--device", "cpu",
        "--batch-size", "2",
        "--cal-tokens", "64",
        "--json",
    ])
    assert p_dm.returncode == 0, f"Dense+MoE convert failed:\n{p_dm.stdout}\n{p_dm.stderr}"
    rep_dm = json.loads(p_dm.stdout)
    assert rep_dm["ok"] is True
    assert rep_dm["layers_skipped_no_cold"] == 1
    assert rep_dm["layers_converted"] == 1
    assert rep_dm["layers"][0]["status"] == "skipped_no_cold_experts"
    assert rep_dm["layers"][1]["status"] == "converted"

    p_dm_ver = _run_cli([
        "--model-dir", str(dense_and_moe),
        "--profile", "rtx5090_sm120a",
        "--verify-only",
        "--json",
    ])
    assert p_dm_ver.returncode == 0
    assert json.loads(p_dm_ver.stdout)["ok"] is True

    # 4. Explicit `--device cuda` under `CUDA_VISIBLE_DEVICES=""` & missing `--model-dir` fail closed with valid JSON
    p_nocuda = _run_cli([
        "--model-dir", str(ckpt_dir),
        "--device", "cuda",
        "--max-layers", "1",
        "--json",
    ])
    assert p_nocuda.returncode != 0
    rep_nc = json.loads(p_nocuda.stdout)
    assert rep_nc["ok"] is False
    assert "CUDA" in rep_nc["error"]

    p_nodir = _run_cli([
        "--model-dir", str(tmp_path / "does_not_exist"),
        "--verify-only",
        "--json",
    ])
    assert p_nodir.returncode != 0
    assert json.loads(p_nodir.stdout)["ok"] is False

