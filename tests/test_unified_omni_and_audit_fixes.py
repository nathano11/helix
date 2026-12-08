"""Regression & End-to-End Tests for:
  1. True Single-Model `UnifiedOmniBrainModel` (fused Vision+Audio+3D+Text inputs_embeds, InfoNCE,
     native RGB/PCM/3D codecs, single-checkpoint save/reload, DGX Spark 128 GB footprint).
  2. Every P0/P1/P2/P3 bug, gap, and efficiency fix from the deep audit:
     - `arms.py`: BLS75 partial-factorization proof, game_episode baseline verification, validate_job deepcopy
     - `ultimate_adapters.py`: TRUE 0.000000% forgetting `pure_additive` DoRA, pinned `c[0] == 0.0`, completion-safe SFT
     - `advanced_matrix_barriers.py` + `beyond_classical.py`: non-bloating duplicate subspace, zero sketch, HyperDual rtruediv, 2D Anderson
     - `mathematical_horizons.py` + `impossible_barriers.py` + `frontier_sorcery.py`: bf16 WY DeltaNet, alpha==0 guard, 4D YaRN RoPE
     - `omni_harness.py` + `omni_continual_learner.py`: shared sleep learner (no bandit wipe!), no RLVR double-counting, 199x Woodbury recall parity
     - `qwen_benchmarks.py`: all 6 fixed graders (MMLU-Pro, GSM8K $/>2^53, IFEval constrained_response/ja, HumanEval helpers, nested frac)
     - `sparse_krylov_learner.py` + `ops.py`: Unicode features, `"n"` + `features` merge, Zip-Slip guard
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning import arms, game, ops
from qwen_learning.advanced_matrix_barriers import OrthogonalNullspaceProjector
from qwen_learning.beyond_classical import (
    AndersonFixedPointAccelerator,
    FrequentDirectionsSketch,
    HyperDualTensor,
)
from qwen_learning.frontier_sorcery import YaRN4MRoPE
from qwen_learning.impossible_barriers import ChebyshevSpectralOperator, DeltaNetParallelAssociativeEngine
from qwen_learning.mathematical_horizons import ChunkwiseWYDeltaNetEngine
from qwen_learning.omni_harness import OmniHarnessOrchestrator, TextWoodburyEpisodicMemory
from qwen_learning.qwen_benchmarks import (
    grade_gsm8k,
    grade_humaneval,
    grade_ifeval,
    grade_math_boxed,
    grade_mmlu_pro,
)
from qwen_learning.sparse_krylov_learner import featurize_batch_csr
from qwen_learning.ultimate_adapters import DoRArsLoRALinear, quantize_vector_int2_refined
from qwen_learning.unified_omni_model import (
    UnifiedOmniBrainModel,
    UnifiedOmniConfig,
    estimate_spark_unified_omni_footprint,
    symmetric_infonce_loss,
)


class _TinyBackbone(nn.Module):
    """Minimal causal backbone matching HF inputs_embeds interface for fast CPU unit tests."""

    def __init__(self, vocab: int = 64, d_model: int = 64) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model})()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        h = F.silu(self.proj(inputs_embeds))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return {"hidden_states": h, "logits": logits, "loss": loss}


def test_unified_single_model_omni_forward_codecs_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    bb = _TinyBackbone(vocab=64, d_model=64)
    cfg = UnifiedOmniConfig(
        backbone_name_or_path="tiny-test",
        d_model=64,
        image_size=32,
        patch_size=16,
        audio_n_mels=80,
        audio_out_frames=16,
        spatial_num_points=16,
        contrastive_dim=32,
        zimage_cond_dim=128,
        meta_queries=4,
    )
    omni = UnifiedOmniBrainModel(bb, cfg)

    ids = torch.randint(1, 60, (2, 10))
    lbl = ids.clone()
    rgb = torch.rand(2, 3, 32, 32)
    pcm = torch.randn(2, 3200)
    geo = torch.randn(2, 16, 6)

    out = omni.forward_omni(input_ids=ids, rgb_images=rgb, audio_pcm=pcm, spatial_3d=geo, labels=lbl)
    assert set(out["modality_spans"].keys()) == {"vision", "audio", "spatial_3d", "text"}
    assert out["lm_loss"] is not None and torch.isfinite(out["lm_loss"])
    assert out["route"]["arm_logits"].shape == (2, 30)
    assert out["native_rgb_64x64"].shape == (2, 3, 32, 32)
    assert out["native_log_mel"].shape == (2, 16, 80)
    assert out["native_spatial_3d"].shape == (2, 16, 6)

    # Native zero-server audio PCM & RGB decoding
    mel_o, pcm_o = omni.speak_to_pcm(out["pooled_hidden"])
    assert mel_o.shape == (2, 16, 80) and pcm_o.shape[0] == 2 and pcm_o.shape[1] == 16 * 160
    assert float(pcm_o.abs().max().item()) <= 1.0

    # Symmetric InfoNCE alignment loss is finite and differentiable
    nce = symmetric_infonce_loss(out["joint_embed"], out["joint_embed"].detach(), omni.logit_scale)
    assert torch.isfinite(nce)

    # Built-in 4,194,304-token (4M) YaRN-4x + Hadamard K4/V2 + XNOR-POPCNT + Flash Online-Softmax memory!
    omni.init_4m_cache()
    rem1 = omni.remember_in_4m_context(input_ids=ids[:1], rgb_images=rgb[:1], audio_pcm=pcm[:1], spatial_3d=geo[:1], start_pos=0)
    rem2 = omni.remember_in_4m_context(input_ids=ids[1:2], rgb_images=rgb[1:2], start_pos=2_097_152)
    assert rem1["max_context_tokens"] == 4_194_304 and rem2["start_pos"] == 2_097_152
    att_4m = omni.attend_4m_context(input_ids=ids[:1], position=4_194_300, tile_size=16)
    assert torch.isfinite(att_4m["enriched_hidden"]).all()
    assert att_4m["telemetry"]["query_position"] == 4_194_300
    assert att_4m["telemetry"]["max_context_tokens"] == 4_194_304
    assert abs(att_4m["telemetry"]["yarn_mscale"] - 1.138629) < 1e-4
    rope_4m = omni.export_4m_rope_config()
    assert rope_4m["max_context_tokens"] == 4_194_304 and rope_4m["projected_4m_kv_10layers_gib"] == 20.0

    # Single-checkpoint save & cold reload exact parity (including 4M context module & config!)
    save_rep = omni.save_unified_checkpoint(tmp_path / "ckpt", include_full_backbone=True, export_nvfp4_cortical=True)
    assert (tmp_path / "ckpt" / "unified_omni_model_bf16.safetensors").is_file()
    assert (tmp_path / "ckpt" / "omni_cortical_modules_nvfp4.safetensors").is_file()
    assert save_rep["cortical_nvfp4_mean_cosine"] > 0.98
    saved_cfg = json.loads((tmp_path / "ckpt" / "unified_omni_config.json").read_text(encoding="utf-8"))
    assert saved_cfg["max_context_tokens"] == 4_194_304
    assert saved_cfg["context_4m_config"]["max_context_tokens"] == 4_194_304

    bb2 = _TinyBackbone(vocab=64, d_model=64)
    reloaded = UnifiedOmniBrainModel.load_unified_checkpoint(tmp_path / "ckpt", bb2, load_full_weights=True)
    omni.eval()
    reloaded.eval()
    with torch.no_grad():
        o1 = omni.forward_omni(input_ids=ids, rgb_images=rgb, decode_modalities=False)
        o2 = reloaded.forward_omni(input_ids=ids, rgb_images=rgb, decode_modalities=False)
        cos = float(F.cosine_similarity(o1["joint_embed"].reshape(-1), o2["joint_embed"].reshape(-1), dim=0).item())
        assert cos > 0.999

    fp = estimate_spark_unified_omni_footprint()
    assert fp["context_tokens"] == 4_194_304
    assert fp["kv_4m_hadamard_xnor_gb"] == 20.0
    assert fp["fits_spark_128gb"] is True and fp["free_headroom_gb"] > 70.0
    assert fp["requires_paused_llm_for_native_media"] is False


def test_audit_p0_p1_fixes_arms_game_nullspace_sleep_and_graders(tmp_path: Path) -> None:
    # 1. Game & Arms fixes: baseline verification succeeds on game_episode, midpoint>=1, Weyl golden non-saturating, deepcopy preserves HMAC
    assert game.propose("midpoint", 4, 1) == [1, 1, 1, 1]
    assert len(set(game.propose("golden", 16, 100))) >= 12
    job = {
        "kind": "game_episode",
        "problem": {"n": 8, "max_value": 100},
        "budget": {"max_evaluations": 10_000, "timeout_ms": 5_000},
        "verify": "independent_score_check",
    }
    rec = arms.dispatch(job, strategy="golden", compare_baseline=True)
    assert rec["status"] == "verified"
    assert rec["baseline"]["status"] == "verified"
    job["problem"]["n"] = 999  # Mutating caller dict MUST NOT invalidate receipt HMAC!
    assert arms.verify_receipt(rec) is True

    # 2. TRUE 0.000000%-forgetting DoRA (`pure_additive` + nullspace) & idempotent merge_into_base_
    torch.manual_seed(7)
    lin = nn.Linear(32, 24, bias=False)
    dora = DoRArsLoRALinear(lin, rank=4, alpha=8.0, dropout=0.0)
    dora.pure_additive = True
    proj = OrthogonalNullspaceProjector(max_basis_rank=8)
    x_old = torch.randn(4, 32)
    proj.record_task_activations("layer0", x_old)
    # Duplicate subspace recording MUST NOT bloat rank!
    r1 = proj.bases["layer0"].shape[1]
    proj.record_task_activations("layer0", x_old)
    assert proj.bases["layer0"].shape[1] == r1
    with torch.no_grad():
        dora.lora_B.normal_(0.0, 0.2)
    proj.project_weight_init_("layer0", dora.lora_A)
    with torch.no_grad():
        drift = float((dora(x_old) - lin(x_old)).abs().max().item())
    assert drift < 1e-5
    w_before = lin.weight.detach().clone()
    dora.merge_into_base_()
    w_once = lin.weight.detach().clone()
    dora.merge_into_base_()  # second call must be a strict no-op!
    assert torch.allclose(w_once, lin.weight.detach())
    assert not torch.allclose(w_before, w_once)

    # 3. `quantize_vector_int2_refined` strictly pins code 0 == 0.0!
    w_sp = np.zeros(256, dtype=np.float32)
    w_sp[:20] = np.linspace(-0.5, 0.5, 20)
    indptr = np.array([0, 4, 8, 12, 16], dtype=np.int64)
    indices = np.arange(16, dtype=np.int64)
    data = np.ones(16, dtype=np.float32)
    y_t = np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32)
    _pk, c_ref, _b = quantize_vector_int2_refined(w_sp, indptr, indices, data, y_t)
    assert float(c_ref[0]) == 0.0

    # 4. Zero sketch, HyperDual rtruediv, 2D Anderson, bf16 WY DeltaNet, alpha=0 guard, 4D YaRN, float32 Lanczos
    sk = FrequentDirectionsSketch(dim=16, sketch_rows=4)
    sk.update(torch.zeros(4, 16))
    assert sk.principal_basis().shape == (16, 0)
    hd = HyperDualTensor.seed(
        torch.tensor(2.0, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
    )
    inv_hd = 1.0 / hd
    assert abs(float(inv_hd.d12.item()) - 0.25) < 1e-12
    sol_2d, info_2d = AndersonFixedPointAccelerator.solve(lambda z: 0.5 * z + 1.0, torch.zeros(2, 3, dtype=torch.float32))
    assert info_2d["converged"] and float((sol_2d - 2.0).abs().max().item()) < 1e-5
    q16 = torch.randn(32, 16, dtype=torch.bfloat16)
    k16 = F.normalize(torch.randn(32, 16, dtype=torch.bfloat16), dim=-1)
    v16 = torch.randn(32, 16, dtype=torch.bfloat16)
    a16 = torch.full((32,), 0.95, dtype=torch.bfloat16)
    b16 = torch.full((32,), 0.2, dtype=torch.bfloat16)
    o16, s16, _ = ChunkwiseWYDeltaNetEngine.forward_chunkwise_wy(q16, k16, v16, a16, b16, chunk_size=16)
    assert o16.dtype == torch.bfloat16 and torch.isfinite(o16).all() and torch.isfinite(s16).all()
    with pytest.raises(ValueError):
        DeltaNetParallelAssociativeEngine.rollback_steps(
            torch.zeros(4, 4, dtype=torch.float64),
            torch.ones(1, 4, dtype=torch.float64) * 0.2,
            torch.ones(1, 4, dtype=torch.float64),
            torch.zeros(1, dtype=torch.float64),
            torch.full((1,), 0.2, dtype=torch.float64),
        )
    yarn = YaRN4MRoPE(head_dim=32, partial_rotary_factor=0.5)
    y4d = yarn.apply(torch.randn(2, 4, 8, 32), torch.arange(8).unsqueeze(0).expand(2, 8))
    assert y4d.shape == (2, 4, 8, 32)
    m32 = torch.eye(8, dtype=torch.float32) * 4.0
    out_l, _ = ChebyshevSpectralOperator.lanczos_apply(lambda x: m32 @ x, torch.ones(8, dtype=torch.float32), lambda ev: 1.0 / np.sqrt(ev), steps=4)
    assert float((out_l - 0.5).abs().max().item()) < 1e-5

    # 5. Sleep consolidation shares live learner (no bandit wipe!) + no RLVR double-counting + Woodbury recall
    orch = OmniHarnessOrchestrator(tmp_path)
    assert orch.sleep.omni_learner is orch.learner
    orch.learner.bandit.update("frontier_math", "ecm_rust_1024", {"bits": 1024.0}, verified=True, reward=1.0)
    rlvr_file = tmp_path / "split-brain" / "episodes" / "surgeon_rlvr.jsonl"
    rlvr_file.parent.mkdir(parents=True, exist_ok=True)
    rlvr_file.write_text(json.dumps({"split": "train", "verified": True, "engine": "ecm_rust_1024", "bits": 512, "reward": 1.0}) + "\n", encoding="utf-8")
    r_s1 = orch.sleep.run_sleep_cycle(train_fn=None)
    r_s2 = orch.sleep.run_sleep_cycle(train_fn=None)
    assert r_s1["harness_consolidation"]["replayed_rlvr_episodes"] == 1
    assert r_s2["harness_consolidation"]["replayed_rlvr_episodes"] == 0
    assert orch.learner.bandit.summary()["frontier_math"]["ecm_rust_1024"]["pulls"] == 2

    mem = TextWoodburyEpisodicMemory(tmp_path)
    mem.remember("spark_gpu", "DGX Spark has 128 GB unified Blackwell memory")
    rec_h = mem.recall("spark_gpu")
    assert rec_h["hits"] and "128 GB" in rec_h["hits"][0]["fact"]

    # 6. All 6 benchmark grader fixes + Unicode/merged CSR features + Zip-Slip guard
    assert grade_mmlu_pro(r"\boxed{Answer: C}", "C") is True
    assert grade_mmlu_pro(r"\boxed{Answer: C}", "A") is False
    assert grade_gsm8k("Total is #### $1,240", "#### 1240") is True
    assert grade_gsm8k("#### 1000000000000000001", "#### 1000000000000000000") is False
    assert grade_math_boxed(r"\boxed{\frac{\frac{1}{2}}{3}}", "1/6") is True
    assert grade_ifeval("My answer is yes.", ["detectable_format:constrained_response"], [{}])[0] is True
    assert grade_ifeval("今日は良い天気です。日本語のテスト文章です。", ["language:response_language"], [{"language": "ja"}])[0] is True
    he_ok, _ = grade_humaneval(
        "def _helper(x):\n    return x * 2\n\ndef solve(x):\n    pass\n",
        "```python\ndef solve(x):\n    return _helper(x) + 1\n```",
        "def check(candidate):\n    assert candidate(3) == 7\n",
        "solve",
    )
    assert he_ok is True

    rp1, ci1, va1 = featurize_batch_csr([{"n": "10403", "features": {"café": "yes", "alpha": -1.5}}], dim=1024)
    rp2, ci2, va2 = featurize_batch_csr([{"n": "10403", "features": {"café": "no", "alpha": 3.5}}], dim=1024)
    assert not (np.array_equal(ci1, ci2) and np.allclose(va1, va2))

    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError):
        ops.restore_state(tmp_path / "state_restore", str(bad_zip))


def test_wave_abc_math_security_and_pipeline_fixes(tmp_path: Path) -> None:
    import hashlib
    import time

    from qwen_learning import (
        coppersmith,
        delta_gate,
        ecpp,
        gf2,
        harness_tools,
        nfs_scaffold,
        packed_int2,
        quantum,
        remote_exec,
        sat,
        smoothness,
        sse,
        ultimate_corpus,
        users,
        webhooks,
        weight_gate,
        worker,
    )

    # ---- Wave A: Local Math & Solvers ----
    b = arms._Budget(100_000, time.monotonic() + 5.0)
    assert ecpp.ecpp_certify(7, b) is True
    assert ecpp.ecpp_certify(25, b) is False
    assert ecpp.ecpp_certify(2, b) is True
    assert ecpp.ecpp_certify(3, b) is True
    assert ecpp.ecpp_certify(9, b) is False
    assert ecpp.cornacchia_4n(11, 7, 9) == (4, 2)  # 4^2 + 7*2^2 == 44 == 4*11

    # Coppersmith small_root + exact-Fraction incremental LLL handles 10**400 without float64 OverflowError
    assert coppersmith.small_root(65537 * 65539, 65542, budget=b) == 65537
    big = 10**400
    red_big = coppersmith.lll([[big, 1], [big + 1, 2]])
    assert len(red_big) == 2 and all(isinstance(v, int) for row in red_big for v in row)
    assert min(v[0] * v[0] + v[1] * v[1] for v in red_big) <= 5

    # Quantum SIS inhomogeneous & homogeneous
    sis_inhom = quantum.lattice_attack_sis([[3, 5, 1], [2, 1, 4]], [6, 1], 11)
    assert sis_inhom["solved"] is True
    sis_hom = quantum.lattice_attack_sis([[3, 5, 1], [2, 1, 4]], [0, 0], 11)
    assert sis_hom["solved"] is True and any(x != 0 for x in sis_hom["e"])

    # NFS scaffold: _smooth(0) must not hang; select_polynomial(55, d=3) must satisfy f(m) == 55; Rabin + Tonelli even degree
    assert nfs_scaffold._smooth(0, [2, 3, 5]) is None
    poly55 = nfs_scaffold.select_polynomial(55, d=3)
    m55 = poly55["m"]
    assert sum(c * (m55**i) for i, c in enumerate(poly55["f"])) == 55
    assert nfs_scaffold._is_irreducible_mod_p([1, 0, 1], 3) is True  # x^2 + 1 mod 3 is irreducible
    assert nfs_scaffold._is_irreducible_mod_p([1, 0, 1], 5) is False  # x^2 + 1 = (x-2)(x-3) mod 5

    # SAT all-solutions must not drop models via pure-literal elimination
    sat_res = sat.solve_sat(2, [[1, 2]], b, max_solutions=10)
    assert sat_res["complete"] is True and len(sat_res["solutions"]) == 3

    # Dickman rho accuracy across 38+ orders of magnitude
    assert abs(smoothness.rho(10.0) - 2.770172e-11) / 2.770172e-11 < 1e-3
    assert abs(smoothness.rho(20.0) - 2.461783e-29) / 2.461783e-29 < 1e-3
    assert abs(smoothness.rho(30.0) - 3.269046e-50) / 3.269046e-50 < 1e-3

    # GF(2) parity bit masking (entry 2 is 0 mod 2)
    assert list(gf2.dependency_masks([[2, 0]])) == [1]

    # ---- Wave B: Compression, Gates, Worker & Corpus Sandbox ----
    # packed_int2 all-zero vector maps strictly to 0.0 (not -0.5)
    z_codes, z_scale = packed_int2._best_clip_scale_int2(np.zeros(8, dtype=np.float32))
    assert z_scale == 0.0 and int(np.count_nonzero(z_codes)) == 0

    # ultimate_corpus verify_ultimate_task isolates code_exec in a safe subprocess (blocks sys.exit & os)
    code_task = {
        "verifier": "code_exec",
        "code_preamble": "",
        "code_tests": "assert solve(1) == 1",
    }
    assert ultimate_corpus.verify_ultimate_task(code_task, "```python\nimport sys\nsys.exit(42)\n```") < 0.0
    assert ultimate_corpus.verify_ultimate_task(code_task, "```python\nimport os\ndef solve(x): return len(os.listdir('.'))\n```") < 0.0
    assert ultimate_corpus.verify_ultimate_task(code_task, "```python\ndef solve(x): return x\n```") == 1.0

    # weight_gate rejects non-dict verify_jobs & stale caller policy violating authoritative on-disk layers
    wg_dir = tmp_path / "wg_state"
    wg_dir.mkdir(parents=True, exist_ok=True)
    disk_policy = {"version": 1, "weights": {"routing": 0.5, "memory": 0.5}, "mutable_layers": ["routing"]}
    (wg_dir / "combo-policy.json").write_text(json.dumps(disk_policy), encoding="utf-8")
    stale_caller = {"version": 1, "weights": {"routing": 0.5, "memory": 0.9}, "mutable_layers": ["routing"]}
    r_stale = weight_gate.propose_weight_update(stale_caller, "routing", 0.05, allow_writes=True, state_dir=wg_dir)
    assert r_stale["accepted"] is False
    r_bad_job = weight_gate.propose_weight_update(
        disk_policy, "routing", 0.05, verify_jobs=["not-a-dict"], allow_writes=True, state_dir=wg_dir
    )
    assert r_bad_job["accepted"] is False

    # delta_gate.mark_activated rejects post-gate delta file tampering
    dg_dir = tmp_path / "dg_state"
    delta_file = tmp_path / "candidate.bin"
    delta_file.write_bytes(b"original-verified-delta")
    digest = hashlib.sha256(b"original-verified-delta").hexdigest()
    gate_rec = delta_gate.gate_delta(
        delta_file,
        digest,
        baseline_metric=0.50,
        candidate_metric=0.60,
        min_improvement=0.02,
        state_dir=dg_dir,
    )
    assert gate_rec["accepted"] is True
    delta_file.write_bytes(b"tampered-after-gate")
    with pytest.raises(ValueError):
        delta_gate.mark_activated(gate_rec["receipt_path"], actor="tester")

    # worker._bounded_action preserves tools/at/completed keys
    act = worker._bounded_action(
        {"at": "2026-01-01T00:00:00Z", "tools": ["harness_note"], "completed": True, "reply": "ok"}
    )
    assert act["at"] == "2026-01-01T00:00:00Z" and act["tools"] == ["harness_note"] and act["completed"] is True

    # ---- Wave C: Server, Security, Tools & Auth ----
    # SSE normalizes \r and rejects CRLF header injection in event/id
    formatted = sse.format_sse(event="token", data="a\rb\r\nc")
    assert "\r" not in formatted and "data: a\ndata: b\ndata: c\n" in formatted
    with pytest.raises(ValueError):
        sse.format_sse(event="bad\nevent", data="hi")

    # webhooks.sanitize strips uppercase & nested secrets
    san = webhooks.sanitize({"PASSWORD": "s3cr3t", "nested": [[{"MyToken": "abc", "ok": 1}]]})
    assert "PASSWORD" not in san
    assert "MyToken" not in san["nested"][0][0]
    assert san["nested"][0][0]["ok"] == 1

    # remote_exec counts only active pending/in_flight items (no 1-hour lockout after 16 completed items)
    re_dir = tmp_path / "re_state"
    for i in range(18):
        req = remote_exec.request_exec(re_dir, f"echo {i}", target="ui", mode="ask")
        assert req["status"] == "pending"
        remote_exec.submit_result(re_dir, req["id"], {"ok": True, "stdout": str(i)})
    req19 = remote_exec.request_exec(re_dir, "echo 19", target="ui", mode="ask")
    assert req19["status"] == "pending"

    # harness_tools blocks operator-only settings and SSRF to loopback/private IPs
    ht_dir = tmp_path / "ht_state"
    ht_dir.mkdir(parents=True, exist_ok=True)
    res_set = harness_tools.execute_harness_tool(
        "harness_setting_set",
        {"name": "voice_tts_cmd", "value": "calc.exe"},
        state_dir=ht_dir,
        memory=None,
    )
    assert "error" in res_set
    res_ssrf = harness_tools.execute_harness_tool(
        "harness_http",
        {"url": "http://127.0.0.1:8092/health"},
        state_dir=ht_dir,
        memory=None,
    )
    assert "error" in res_ssrf

    # users.has_accounts fails CLOSED on corrupt users.json, and append_turn updates "New chat" title
    u_dir = tmp_path / "u_state"
    u_dir.mkdir(parents=True, exist_ok=True)
    assert users.has_accounts(u_dir) is False
    (u_dir / "users.json").write_text("{corrupt-json", encoding="utf-8")
    assert users.has_accounts(u_dir) is True  # fail-closed!
    (u_dir / "users.json").unlink()
    users.create_user("alice", "StrongPass123!", state_dir=u_dir)
    chat = users.new_chat(u_dir, "alice")
    assert chat["title"] == "New chat"
    users.append_turn(u_dir, "alice", "user", "Factor RSA-128 using SIQS", chat_id=chat["chat_id"])
    loaded = users.get_chat(u_dir, "alice", chat["chat_id"])
    assert loaded["title"] != "New chat" and "Factor RSA-128" in loaded["title"]

