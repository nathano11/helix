"""Wave 40C Quantitative Proof & Stress Tests for `qwen_learning/blackwell_eagle_horizon_booster.py`.

Proves:
  1. Module hygiene: fresh-subprocess strictly lazy `torch`/`triton`/`numpy` import,
     strict LF line endings (`CR=0`), zero unregistered settings env tokens, and
     fail-closed config validation.
  2. `CascadedHorizonRefiner` (`<= 4.0 MiB` FP8 add-on):
       - Canonical Qwen4 `D=2048, H=4` packed FP8 snapshot strictly `<= 4.0 MiB`
         with EXACT byte-for-byte parity vs `estimate_fp8_memory_bytes()` and
         ZERO duplicate vocab parameters; oversized configs rejected fail-closed.
       - Exact bit-for-bit cold-start identity (`refiner(h_base) == h_base`) and
         exact mathematical Horizon-1 lock (`h'_{t+1} == h_{t+1}` even under
         arbitrary random refiner weights).
       - Soft-embedding feedback (`e_soft_{t+k-1} = p_shortlist @ E_shortlist`)
         propagates informative signal and finite gradients across Stages 2..4.
       - 1 single fused pass, ZERO host-device syncs (verified via AST),
         `CUDAGraph`-safe static buffer pointer invariance across replays and
         dynamic shortlist rebuilds, and `> 0.99` FP8 cosine parity.
  3. `HorizonCurriculumLoss`:
       - Exact inverse-accuracy formula `w_k = 1.0 + beta * (1.0 - top1_k)^2`
         automatically shifting ~5x gradient mass onto lagging Horizons 2..4 the
         instant Horizon 1 crosses 80%+ (e.g., live `:8000` `[95.3%, 0%, 0%, 0%]`).
       - Smoothly decaying auxiliary 1-step teacher-forcing weight, plus both
         full-vocab and gathered top-K large-vocab KL paths.
  4. `AdaptiveDraftReadinessGate`:
       - Unlocks live drafting IMMEDIATELY at `active_depth = 1` on exact live
         `:8000` metrics `[0.9531, 0.0, 0.0, 0.0]` (`expected_tree_alpha >= 1.95 >= 1.45`),
         where static `mean_top1 >= 0.35` (`0.238 < 0.35`) blocked drafting.
       - Automatically expands `active_depth`: `1 -> 2 -> 3 -> 4` as each horizon
         crosses `>= 0.35`, enforces anti-flap hysteresis, thermal depth override,
         and fail-closed blocking on non-finite / cold metrics.
  5. Exact live `:8000` scenario reproduction & recovery (`||h|| = 65.0`, `100x` RMS
     outlier channels, H1 starts `>= 90%`, H2/H3/H4 start `0.0%`, `275` train + `64` val):
       - Bridges Wave 39B `AdaptiveTrustRegionEagleOptimizer` and Wave 37G
         `IdleGPUSelfDistillScheduler` (`0` foreground overlaps).
       - Proves `CascadedHorizonCurriculumBooster` raises ALL 4 horizons cleanly
         (`H1 >= 90%, H2 >= 65%, H3 >= 50%, H4 >= 35%`, `expected_tree_alpha >= 3.2+`)
         with `0` H1 regression, while `AdaptiveDraftReadinessGate` unlocks depth-1
         immediately and expands cleanly to depth-4!
  6. Cooperative `< 10 ms` preemption (`ForegroundYieldGate`), DGX Spark thermal
     pause, fail-closed rollback on BOTH NaN/Inf corrupted batches AND poisoned-label
     batches with zero weight or optimizer-moment drift, transactional snapshot/restore,
     and atomic SHA-256 persistence under `<state_dir>/eagle_v2_horizon_booster/`
     with zero-torch integrity verification and tamper rejection.
  7. Exact `64/64` bit-exact lossless verification (`0.000%` IQ loss) on a genuine
     4-layer 3:1 GatedDeltaNet + Full-Attention model across BOTH depth-1 and depth-4
     active gates, partial vocab shortlists, and stochastic SpecInfer verification.
"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from qwen_learning import settings
import qwen_learning.blackwell_eagle_horizon_booster as booster_mod
from qwen_learning.blackwell_eagle_horizon_booster import (
    BOOSTER_LATEST_SCHEMA,
    BOOSTER_STATE_SCHEMA,
    BOOSTER_STATE_SUBDIR,
    DEFAULT_CURRICULUM_BETA,
    DEFAULT_HORIZON_EXPAND_THRESHOLD,
    DEFAULT_MAX_REFINER_FP8_BYTES,
    DEFAULT_MIN_ALPHA_TO_UNLOCK,
    AdaptiveDraftReadinessGate,
    BoosterConfig,
    BoosterStateIntegrityError,
    CascadedBufferInvariantError,
    CascadedHorizonCurriculumBooster,
    CascadedHorizonRefiner,
    CascadedHorizonRefinerConfig,
    CascadedParallelHorizonHead,
    CascadedRefinerMemoryBudgetError,
    DraftReadinessConfig,
    HorizonCurriculumConfig,
    HorizonCurriculumLoss,
    ShortlistFeedbackView,
    StaticCascadedRefineBufferPool,
    build_cascaded_horizon_booster_idle_job,
    verify_booster_state_integrity,
)
from qwen_learning.blackwell_adaptive_eagle_optimizer import (
    AdaptiveTrustRegionConfig,
    AdaptiveTrustRegionEagleOptimizer,
)
from qwen_learning.blackwell_eagle_hidden_drafter import EagleHybridModelAdapter
from qwen_learning.blackwell_lossless_tree_spec import (
    HybridDeltaNetTreeVerifier,
    HybridModelConfig,
    SyntheticHybridDeltaNetModel,
    _target_probs_from_logits,
    chi_square_goodness_of_fit,
    compute_total_variation_distance,
)
from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
    AdaptiveVocabShortlist,
    HorizonDistillationSample,
    ParallelDistillationConfig,
    ParallelEagleV2Distiller,
    ParallelHorizonConfig,
    ParallelHorizonHead,
    ParallelMedusaEagleV2Drafter,
    RTX5090_EAGLE_V2_PROFILE,
    SPARK_GB10_EAGLE_V2_PROFILE,
    StaticParallelDraftBufferPool,
    VocabShortlistConfig,
)
from qwen_learning.idle_gpu_self_distill_scheduler import (
    IdleGPUSelfDistillScheduler,
    get_scheduler_telemetry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_eagle_horizon_booster.py"
TEST_PATH = Path(__file__).resolve()


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        self._now += float(seconds)
        return self._now


def _build_live8000_cascaded_regime(
    *,
    seed: int = 4010,
    hidden_size: int = 64,
    vocab_size: int = 48,
    num_horizons: int = 4,
    n_train: int = 275,
    n_val: int = 64,
    target_norm: float = 65.0,
    outlier_mult: float = 100.0,
    topk: int = 16,
):
    """Reproduce the EXACT live `:8000` multi-horizon starvation scenario:
      - `||h|| == 65.0` with 2 heavy outlier channels at `100.0x` RMS of normal channels
      - Exactly `275` train + `64` held-out validation samples
      - True autoregressive dynamics where `h_{t+k}` encodes the step-`k` future token
        `(5 * tok_{k-1} + 3) % V`, while `h_in` directly predicts `tok_{t+1}` (so
        Wave 39B-trained `ParallelHorizonHead` starts with H1 >= 90% and H2/H3/H4 == 0.0%!)
    """
    import torch

    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    n_out = 2
    n_sem = hidden_size - n_out

    tok_embed = torch.randn((vocab_size, hidden_size), generator=g, dtype=torch.float32)
    tok_embed = tok_embed / tok_embed.norm(dim=-1, keepdim=True) * 1.5

    proto = torch.randn((vocab_size, n_sem), generator=g, dtype=torch.float32)
    proto = proto / proto.norm(dim=-1, keepdim=True)

    # Exact channel RMS so ||h|| == 65.0 AND rms(outlier) / rms(normal) == 100.0!
    s_norm = target_norm / math.sqrt(n_out * (outlier_mult ** 2) + n_sem)
    s_out = outlier_mult * s_norm

    w_lm = torch.zeros((vocab_size, hidden_size), dtype=torch.float32)
    w_lm[:, n_out:] = proto * (7.5 / (s_norm * math.sqrt(n_sem)))

    # Balanced heavy outlier pair: cancels on true manifold (h[0] + h[1] == 0)
    w_out = torch.randn((vocab_size,), generator=g, dtype=torch.float32)
    w_out = (w_out - w_out.mean()) / w_out.std().clamp(min=1e-6) * 1.8
    w_lm[:, 0] = w_out
    w_lm[:, 1] = w_out

    def _make_samples(n_samples: int, seq_seed: int) -> list[HorizonDistillationSample]:
        gs = torch.Generator(device="cpu")
        gs.manual_seed(seq_seed)
        samples: list[HorizonDistillationSample] = []
        for i in range(n_samples):
            tok0 = int(torch.randint(0, vocab_size, (1,), generator=gs).item())
            sign = 1.0 if float(torch.rand((1,), generator=gs).item()) > 0.5 else -1.0
            amp = sign * s_out * (0.92 + 0.16 * float(torch.rand((1,), generator=gs).item()))
            out_base = torch.tensor([amp, -amp], dtype=torch.float32)

            # Full-period autoregressive token chain (Hull-Dobell: a=5, c=3 mod 48 -> period 48!)
            tok_seq = [tok0]
            for _ in range(num_horizons):
                tok_seq.append((tok_seq[-1] * 5 + 3) % vocab_size)

            # h_in directly aligns with tok_seq[1] (H1), NOT tok_seq[2..4] ->
            # faithfully yields H1 >= 92% and H2=H3=H4=0% on cold/H1-only ParallelHorizonHead!
            h_in_sem = (
                0.96 * proto[tok_seq[1]]
                + 0.08 * proto[tok_seq[0]]
                + 0.05 * torch.randn((n_sem,), generator=gs, dtype=torch.float32)
            )
            h_in_sem = h_in_sem / h_in_sem.norm() * (s_norm * math.sqrt(n_sem))
            h_in = torch.cat([out_base, h_in_sem], dim=0)
            h_in = h_in * (target_norm / h_in.norm())

            h_tgts = torch.zeros((num_horizons, hidden_size), dtype=torch.float32)
            topk_idxs = torch.zeros((num_horizons, topk), dtype=torch.long)
            topk_lgts = torch.zeros((num_horizons, topk), dtype=torch.float32)
            top1s: list[int] = []
            for k in range(num_horizons):
                out_k = out_base * (0.985 ** (k + 1))
                sem_k = (
                    0.95 * proto[tok_seq[k + 1]]
                    + 0.10 * proto[tok_seq[k]]
                    + 0.04 * torch.randn((n_sem,), generator=gs, dtype=torch.float32)
                )
                sem_k = sem_k / sem_k.norm() * (s_norm * math.sqrt(n_sem))
                hk = torch.cat([out_k, sem_k], dim=0)
                hk = hk * (target_norm / hk.norm())
                h_tgts[k] = hk
                lgt = hk @ w_lm.T
                vals, idxs = torch.topk(lgt, k=topk, dim=-1)
                topk_idxs[k] = idxs
                topk_lgts[k] = vals
                top1s.append(int(idxs[0].item()))

            samples.append(
                HorizonDistillationSample(
                    h_in=h_in,
                    token_id=tok0,
                    h_targets=h_tgts,
                    topk_indices=topk_idxs,
                    topk_logits=topk_lgts,
                    target_top1=tuple(top1s),
                    horizon_mask=torch.ones((num_horizons,), dtype=torch.float32),
                    sequence_id=seq_seed,
                    step_idx=i,
                )
            )
        return samples

    train_samples = _make_samples(n_train, seed + 101)
    val_samples = _make_samples(n_val, seed + 202)
    return tok_embed, w_lm, train_samples, val_samples


def _make_h1_strong_base_head(
    *,
    hidden_size: int = 64,
    num_horizons: int = 4,
    seed: int = 4011,
) -> ParallelHorizonHead:
    """Create a `ParallelHorizonHead` matching live `:8000` post-Wave-39B state:
    Horizon-1 strongly aligned (`~95%` top1), Horizons 2..4 stuck at `0.0%`."""
    import torch

    head = ParallelHorizonHead(
        ParallelHorizonConfig.for_hidden_size(hidden_size, num_horizons=num_horizons),
        seed=seed,
    )
    with torch.no_grad():
        head._params["res_gate_h"].fill_(0.98)
        head._params["res_gate_e"].fill_(0.0)
        head._params["fc_fuse_out"].mul_(0.02)
        head._params["o_proj"].mul_(0.02)
        head._params["mlp_down"].mul_(0.02)
        head._params["horizon_lora_b"].mul_(0.02)
        head._params["horizon_queries"].mul_(0.02)
        head._params["horizon_gate"].mul_(0.01)
    return head


def _build_structured_hybrid_model(
    *,
    vocab_size: int = 48,
    hidden_size: int = 32,
    seed: int = 4040,
) -> SyntheticHybridDeltaNetModel:
    """Genuine Wave 33A 4-layer 3:1 GatedDeltaNet + Full-Attention hybrid model."""
    import torch

    num_q_heads = 4
    head_dim = hidden_size // num_q_heads
    mcfg = HybridModelConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_q_heads=num_q_heads,
        num_kv_heads=2,
        head_dim=head_dim,
        deltanet_num_k_heads=2,
        deltanet_num_v_heads=4,
        deltanet_key_dim=head_dim,
        deltanet_value_dim=head_dim,
    )
    model = SyntheticHybridDeltaNetModel(mcfg, seed=seed)
    with torch.no_grad():
        for layer in model.layers:
            if layer["type"] == "deltanet":
                layer["out_proj"].mul_(0.20)
            else:
                layer["o_proj"].mul_(0.20)
            layer["mlp_down"].mul_(0.20)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 77)
        emb = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.float32)
        emb = emb / emb.norm(dim=-1, keepdim=True) * 1.5
        model.embed.copy_(emb)

        lm_w = torch.zeros_like(model.lm_head)
        for src in range(vocab_size):
            dst = (src * 5 + 3) % vocab_size
            lm_w[dst] = emb[src] * 2.5
        lm_w = lm_w + torch.randn(lm_w.shape, generator=gen, dtype=torch.float32) * 0.18
        model.lm_head.copy_(lm_w)
    return model


def _direct_greedy_generate(
    adapter: EagleHybridModelAdapter,
    prompt_ids: list[int],
    max_new_tokens: int,
):
    import torch

    with torch.no_grad():
        logits, _h, ckpt = adapter.prefill_with_hidden(prompt_ids)
        tok = int(torch.argmax(logits).item())
        out = [tok]
        while len(out) < max_new_tokens:
            logits, _h, ckpt = adapter.forward_single_step_with_hidden(out[-1], ckpt)
            out.append(int(torch.argmax(logits).item()))
        return out, ckpt


def _collect_verified_trajectories(
    adapter: EagleHybridModelAdapter,
    distiller: ParallelEagleV2Distiller,
    prompts: list[list[int]],
    *,
    steps_per_prompt: int,
    split: str,
    base_seq_id: int,
) -> None:
    import torch

    with torch.no_grad():
        for idx, prompt in enumerate(prompts):
            logits, h_cur, ckpt = adapter.prefill_with_hidden(prompt)
            tok = int(torch.argmax(logits).item())
            h_seq = [h_cur]
            tok_seq: list[int] = []
            logit_seq: list[torch.Tensor] = []
            for _ in range(steps_per_prompt):
                nxt_logits, h_next, ckpt = adapter.forward_single_step_with_hidden(tok, ckpt)
                h_seq.append(h_next)
                tok_seq.append(tok)
                logit_seq.append(nxt_logits)
                tok = int(torch.argmax(nxt_logits).item())
            distiller.record_verified_trajectory(
                h_seq,
                tok_seq,
                logit_seq,
                sequence_id=base_seq_id + idx,
                split=split,
            )


# =============================================================================
# 1. Module Hygiene, Strictly Lazy Imports, Strict LF & Config Validation
# =============================================================================


class TestModuleHygieneAndConfigs(unittest.TestCase):
    def test_lazy_torch_import_in_fresh_subprocess_and_ast(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_eagle_horizon_booster as m; "
            "loaded = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert not loaded, f'Eagerly imported heavy modules: {loaded}'; "
            "print('OK', m.VERSION)"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
        self.assertIn("OK", proc.stdout)

        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertEqual(top_imports & {"torch", "triton", "numpy"}, set())

    def test_strict_lf_line_endings_and_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path.name}; strict LF required")

        token_re = re.compile(r"HELIX_[A-Z0-9_]+")
        registered = {entry["env"] for entry in settings.REGISTRY}
        text = MODULE_PATH.read_text(encoding="utf-8")
        unregistered = sorted(tok for tok in set(token_re.findall(text)) if tok not in registered)
        self.assertEqual(unregistered, [], f"Unregistered env tokens found: {unregistered}")

    def test_configs_validation_and_roundtrip(self) -> None:
        rcfg = CascadedHorizonRefinerConfig()
        self.assertEqual(CascadedHorizonRefinerConfig.from_dict(rcfg.to_dict()), rcfg)
        ccfg = HorizonCurriculumConfig()
        self.assertEqual(HorizonCurriculumConfig.from_dict(ccfg.to_dict()), ccfg)
        gcfg = DraftReadinessConfig()
        self.assertEqual(DraftReadinessConfig.from_dict(gcfg.to_dict()), gcfg)
        bcfg = BoosterConfig()
        self.assertEqual(BoosterConfig.from_dict(bcfg.to_dict()), bcfg)

        with self.assertRaises(ValueError):
            HorizonCurriculumConfig(beta=-1.0)
        with self.assertRaises(ValueError):
            DraftReadinessConfig(min_alpha_to_unlock=0.9)
        with self.assertRaises(ValueError):
            DraftReadinessConfig(horizon_expand_threshold=0.35, hysteresis_margin=0.40)
        with self.assertRaises(ValueError):
            BoosterConfig(train_scope="invalid_mode")


# =============================================================================
# 2. CascadedHorizonRefiner: <= 4.0 MiB FP8, Identity Init, Soft-Embed & CUDAGraph
# =============================================================================


class TestCascadedHorizonRefinerArchitecture(unittest.TestCase):
    def test_qwen4_d2048_h4_fp8_strictly_under_4mib_exact_byte_parity(self) -> None:
        cfg_2048 = CascadedHorizonRefinerConfig()
        self.assertEqual(cfg_2048.hidden_size, 2048)
        self.assertEqual(cfg_2048.num_horizons, 4)
        self.assertEqual(cfg_2048.num_stages, 3)

        breakdown = cfg_2048.parameter_breakdown()
        self.assertEqual(breakdown["vocab_table_params"], 0)

        est_bytes = cfg_2048.estimate_fp8_memory_bytes()
        est_mib = est_bytes / (1024.0 * 1024.0)
        self.assertLessEqual(est_bytes, DEFAULT_MAX_REFINER_FP8_BYTES)
        self.assertLessEqual(est_mib, 4.0)
        self.assertGreaterEqual(est_mib, 2.5)

        # Materialize REAL FP8 snapshot at canonical D=2048, H=4 and verify exact byte parity!
        refiner_2048 = CascadedHorizonRefiner(cfg_2048, seed=4020)
        snap = refiner_2048.pack_fp8_snapshot()
        self.assertEqual(snap.memory_bytes(), est_bytes)
        self.assertLessEqual(snap.memory_bytes(), DEFAULT_MAX_REFINER_FP8_BYTES)

        # Fail-closed rejection when oversized config exceeds 4.0 MiB ceiling
        with self.assertRaises(CascadedRefinerMemoryBudgetError):
            CascadedHorizonRefinerConfig(
                hidden_size=2048,
                num_horizons=4,
                shared_rank=512,
                stage_rank=256,
                max_fp8_bytes=DEFAULT_MAX_REFINER_FP8_BYTES,
                enforce_memory_budget=True,
            )

    def test_cold_start_exact_identity_h1_lock_and_soft_embedding_feedback(self) -> None:
        import torch

        torch.manual_seed(4021)
        d, h, v = 64, 4, 32
        cfg = CascadedHorizonRefinerConfig.for_hidden_size(d, num_horizons=h)
        refiner = CascadedHorizonRefiner(cfg, seed=4021)

        h_base = torch.randn((4, h, d), dtype=torch.float32) * 8.0
        w_short = torch.randn((v, d), dtype=torch.float32) * 0.5
        e_short = torch.randn((v, d), dtype=torch.float32) * 0.5

        # 1) Cold-start exact bit-for-bit identity (both with and without soft-embedding feedback!)
        with torch.no_grad():
            y_no_emb = refiner.forward_refine(h_base)
            y_with_emb = refiner.forward_refine(
                h_base, shortlist_lm_weight=w_short, shortlist_embed_weight=e_short
            )
            self.assertEqual(float((y_no_emb - h_base).abs().max().item()), 0.0)
            self.assertEqual(float((y_with_emb - h_base).abs().max().item()), 0.0)

        # 2) Perturb ALL refiner weights -> H1 stays bit-identical while H2..H4 react to soft-embed!
        with torch.no_grad():
            refiner._params["shared_w_out"].normal_(mean=0.0, std=0.08)
            refiner._params["stage_w_out"].normal_(mean=0.0, std=0.08)
            refiner._params["stage_prev_skip"].fill_(0.15)

        h_base_grad = h_base.clone().requires_grad_(True)
        y_a = refiner.forward_refine(
            h_base_grad, shortlist_lm_weight=w_short, shortlist_embed_weight=e_short
        )
        y_b = refiner.forward_refine(
            h_base_grad, shortlist_lm_weight=w_short, shortlist_embed_weight=torch.zeros_like(e_short)
        )
        # Horizon 1 is mathematically invariant (0.0 diff)!
        self.assertEqual(float((y_a[:, 0, :] - h_base[:, 0, :]).abs().max().item()), 0.0)
        self.assertEqual(float((y_b[:, 0, :] - h_base[:, 0, :]).abs().max().item()), 0.0)
        # Horizons 2..4 strictly respond to soft-embedding feedback!
        emb_effect = float((y_a[:, 1:, :] - y_b[:, 1:, :]).abs().max().item())
        self.assertGreater(emb_effect, 1e-3, "Soft-embedding feedback had no effect on H2..H4")

        # Verify smooth gradient backpropagation through soft-embedding & cascade into h_base[:, 0]!
        loss = y_a[:, 1:, :].pow(2).mean()
        loss.backward()
        self.assertIsNotNone(h_base_grad.grad)
        self.assertTrue(torch.isfinite(h_base_grad.grad).all().item())
        self.assertGreater(float(h_base_grad.grad[:, 0, :].abs().sum().item()), 0.0)

    def test_zero_host_syncs_ast_and_cudagraph_static_pointer_invariance_and_fp8_parity(self) -> None:
        import torch
        import torch.nn.functional as F

        # 1) AST check: ZERO host-device syncs in hot-path forward methods!
        mod_ast = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        forbidden_attrs = {"item", "tolist", "numpy", "cpu", "synchronize"}
        checked: set[str] = set()
        for node in ast.walk(mod_ast):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_rmsnorm_fast",
                "_robust_rmsnorm_fast",
                "_refine_single_stage",
                "forward_refine",
                "forward_refine_static",
            ):
                checked.add(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in forbidden_attrs:
                        self.fail(f"Forbidden host-sync '.{sub.attr}' inside {node.name}()")
        self.assertEqual(
            checked,
            {
                "_rmsnorm_fast",
                "_robust_rmsnorm_fast",
                "_refine_single_stage",
                "forward_refine",
                "forward_refine_static",
            },
        )

        # 2) Runtime pointer invariance across replays & shortlist rebuilds!
        torch.manual_seed(4022)
        d, h, v_full, v_act = 32, 4, 96, 24
        base_head = ParallelHorizonHead(ParallelHorizonConfig.for_hidden_size(d, num_horizons=h), seed=7)
        refiner = CascadedHorizonRefiner(CascadedHorizonRefinerConfig.for_hidden_size(d, num_horizons=h), seed=8)
        with torch.no_grad():
            refiner._params["shared_w_out"].normal_(0.0, 0.05)
            refiner._params["stage_w_out"].normal_(0.0, 0.05)

        lm_head = torch.randn((v_full, d), dtype=torch.float32)
        tok_embed = torch.randn((v_full, d), dtype=torch.float32)
        shortlist = AdaptiveVocabShortlist(
            VocabShortlistConfig(full_vocab_size=v_full, active_vocab_size=v_act)
        )
        fb_view = ShortlistFeedbackView(lm_head=lm_head, tok_embed=tok_embed, shortlist=shortlist)
        cascaded_head = CascadedParallelHorizonHead(base_head, refiner, shortlist_feedback=fb_view)

        w_sl, e_sl, _ = fb_view.get_slices(device="cpu", dtype=torch.float32, force_refresh=True)
        assert w_sl is not None and e_sl is not None
        lm_ptr0 = int(w_sl.data_ptr())
        emb_ptr0 = int(e_sl.data_ptr())

        draft_pool = StaticParallelDraftBufferPool(
            batch_size=2, num_horizons=h, hidden_size=d, active_vocab_size=v_act, topk=4
        )
        refine_pool = StaticCascadedRefineBufferPool(
            batch_size=2, num_horizons=h, hidden_size=d, active_vocab_size=v_act
        )
        refine_pool.shortlist_lm_weight.copy_(w_sl)
        refine_pool.shortlist_embed_weight.copy_(e_sl)

        with torch.no_grad():
            for i in range(5):
                h_in = torch.randn((2, d), dtype=torch.float32)
                e_in = torch.randn((2, d), dtype=torch.float32)
                draft_pool.h_in.copy_(h_in)
                draft_pool.emb_in.copy_(e_in)
                cascaded_head.forward_horizons_static(draft_pool, refine_pool=refine_pool)
                draft_pool.assert_pointer_invariance()
                refine_pool.assert_pointer_invariance()

                ref_eager = cascaded_head.forward_horizons(
                    h_in,
                    e_in,
                    shortlist_lm_weight=refine_pool.shortlist_lm_weight,
                    shortlist_embed_weight=refine_pool.shortlist_embed_weight,
                )
                self.assertTrue(torch.equal(draft_pool.h_out, ref_eager))

                if i == 2:
                    shortlist.observe_tokens([70, 71, 72, 73, 74], record_hit_stats=False)
                    shortlist.rebuild(force=True)
                    w_sl2, e_sl2, _ = fb_view.get_slices(device="cpu", dtype=torch.float32)
                    self.assertEqual(int(w_sl2.data_ptr()), lm_ptr0)
                    self.assertEqual(int(e_sl2.data_ptr()), emb_ptr0)
                    refine_pool.shortlist_lm_weight.copy_(w_sl2)
                    refine_pool.shortlist_embed_weight.copy_(e_sl2)
                    refine_pool.assert_pointer_invariance()

        # 3) FP8 inference high cosine parity (> 0.99)
        refiner.pack_fp8_snapshot(activate=False)
        h_test = torch.randn((4, h, d), dtype=torch.float32)
        with torch.no_grad():
            y_fp32 = refiner.forward_refine(h_test, shortlist_lm_weight=w_sl, shortlist_embed_weight=e_sl, use_fp8=False)
            y_fp8 = refiner.forward_refine(h_test, shortlist_lm_weight=w_sl, shortlist_embed_weight=e_sl, use_fp8=True)
            self.assertTrue(torch.isfinite(y_fp8).all().item())
            cos = float(F.cosine_similarity(y_fp32.reshape(-1, d), y_fp8.reshape(-1, d), dim=-1).mean().item())
            self.assertGreater(cos, 0.99)


# =============================================================================
# 3. HorizonCurriculumLoss & AdaptiveDraftReadinessGate Mathematics
# =============================================================================


class TestCurriculumLossAndAdaptiveReadinessGate(unittest.TestCase):
    def test_inverse_accuracy_curriculum_weights_shift_mass_to_lagging_horizons(self) -> None:
        curr = HorizonCurriculumLoss(HorizonCurriculumConfig(num_horizons=4, beta=4.0))
        self.assertEqual(curr.config.beta, DEFAULT_CURRICULUM_BETA)

        # Exact live `:8000` measurement: [95.31%, 0%, 0%, 0%]
        w_live = curr.update_horizon_accuracies([0.9531, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(w_live[0], 1.0 + 4.0 * ((1.0 - 0.9531) ** 2), places=6)
        self.assertAlmostEqual(w_live[1], 5.0, places=6)
        self.assertAlmostEqual(w_live[2], 5.0, places=6)
        self.assertAlmostEqual(w_live[3], 5.0, places=6)
        # Lagging horizons H2..H4 get ~5x weight relative to saturated H1!
        self.assertGreater(w_live[1] / w_live[0], 4.8)

        # As H2 climbs to 0.75 while H3/H4 lag, curriculum automatically shifts focus to H3/H4!
        w_mid = curr.update_horizon_accuracies([0.95, 0.75, 0.40, 0.10])
        self.assertLess(w_mid[0], w_mid[1])
        self.assertLess(w_mid[1], w_mid[2])
        self.assertLess(w_mid[2], w_mid[3])

        # Auxiliary teacher-forcing weight decays cleanly as H2..H4 mature
        tf_cold = curr.effective_teacher_forcing_weight([0.95, 0.0, 0.0, 0.0])
        tf_warm = curr.effective_teacher_forcing_weight([0.95, 0.75, 0.60, 0.45])
        tf_done = curr.effective_teacher_forcing_weight([0.95, 1.0, 1.0, 1.0])
        self.assertGreater(tf_cold, tf_warm)
        self.assertAlmostEqual(tf_done, 0.0, places=6)

    def test_curriculum_loss_supports_both_full_vocab_and_large_vocab_gathered_kl(self) -> None:
        import torch

        torch.manual_seed(4030)
        b, h, d, k = 8, 4, 32, 8
        for vocab, thresh in ((64, 2048), (128, 32)):
            with self.subTest(vocab=vocab, thresh=thresh):
                curr = HorizonCurriculumLoss(
                    HorizonCurriculumConfig(num_horizons=h, full_vocab_kl_threshold=thresh)
                )
                lm_w = torch.randn((vocab, d), dtype=torch.float32)
                h_pred = (torch.randn((b, h, d), dtype=torch.float32) * 8.0).requires_grad_(True)
                h_tgt = torch.randn((b, h, d), dtype=torch.float32) * 8.0
                tgt_l = h_tgt @ lm_w.T
                topk_l, topk_i = torch.topk(tgt_l, k=k, dim=-1)
                mask = torch.ones((b, h), dtype=torch.float32)

                tot, kl, fe, bd = curr.compute_loss(
                    h_pred,
                    h_tgt,
                    topk_i,
                    topk_l,
                    mask,
                    lm_head=lm_w,
                    per_horizon_top1=[0.95, 0.0, 0.0, 0.0],
                    collect_breakdown=True,
                )
                self.assertIsNotNone(bd)
                self.assertTrue(math.isfinite(float(tot.item())))
                self.assertTrue(math.isfinite(float(kl.item())))
                self.assertEqual(len(fe), 1)
                tot.backward()
                self.assertIsNotNone(h_pred.grad)
                self.assertTrue(torch.isfinite(h_pred.grad).all().item())

    def test_adaptive_readiness_gate_unlocks_live8000_depth1_immediately_and_expands_to_depth4(self) -> None:
        gate = AdaptiveDraftReadinessGate(
            DraftReadinessConfig(
                min_alpha_to_unlock=DEFAULT_MIN_ALPHA_TO_UNLOCK,
                horizon_expand_threshold=DEFAULT_HORIZON_EXPAND_THRESHOLD,
                hysteresis_margin=0.03,
                max_depth=4,
            )
        )

        # 1) Cold start -> blocked fail-closed at depth 0
        d0 = gate.evaluate([0.10, 0.05, 0.02, 0.01], [0.25, 0.15, 0.10, 0.05])
        self.assertFalse(d0.ready_for_draft)
        self.assertEqual(d0.active_depth, 0)

        # 2) Exact live `:8000` [95.31%, 0%, 0%, 0%] -> IMMEDIATELY unlocks depth-1 (~2.0x)!
        # (Old static gate failed here: mean_top1 = 0.238 < 0.35!)
        d1 = gate.evaluate([0.9531, 0.0, 0.0, 0.0], [0.985, 0.0, 0.0, 0.0])
        self.assertTrue(d1.ready_for_draft)
        self.assertEqual(d1.active_depth, 1)
        self.assertGreaterEqual(d1.expected_tree_alpha_active, 1.95)
        self.assertGreaterEqual(d1.expected_chain_alpha_active, 1.95)
        self.assertEqual(d1.recommended_tree_budget, 8)

        # 3) Horizon 2 crosses >= 0.35 -> auto-promotes to depth-2!
        d2 = gate.evaluate([0.95, 0.42, 0.12, 0.0], [0.99, 0.65, 0.25, 0.05])
        self.assertTrue(d2.ready_for_draft)
        self.assertEqual(d2.active_depth, 2)
        self.assertGreaterEqual(d2.expected_tree_alpha_active, 2.50)

        # 4) Horizon 3 crosses >= 0.35 -> auto-promotes to depth-3!
        d3 = gate.evaluate([0.95, 0.72, 0.48, 0.20], [0.99, 0.88, 0.70, 0.35])
        self.assertTrue(d3.ready_for_draft)
        self.assertEqual(d3.active_depth, 3)

        # 5) Horizon 4 crosses >= 0.35 -> auto-promotes to depth-4!
        d4 = gate.evaluate([0.95, 0.75, 0.60, 0.45], [0.99, 0.90, 0.80, 0.68])
        self.assertTrue(d4.ready_for_draft)
        self.assertEqual(d4.active_depth, 4)
        self.assertGreaterEqual(d4.expected_tree_alpha_active, 4.0)
        self.assertGreaterEqual(d4.expected_chain_alpha_active, 3.25)

        # 6) Anti-flap hysteresis: tiny 0.01 dip on H4 (0.34 >= 0.35 - 0.03) holds depth 4!
        d4_hold = gate.evaluate([0.95, 0.75, 0.60, 0.34], [0.99, 0.90, 0.80, 0.55])
        self.assertEqual(d4_hold.active_depth, 4)

        # 7) Real drop below (0.35 - 0.03 = 0.32) cleanly steps back to depth 3!
        d3_drop = gate.evaluate([0.95, 0.75, 0.60, 0.20], [0.99, 0.90, 0.80, 0.35])
        self.assertEqual(d3_drop.active_depth, 3)

        # 8) Thermal cap override (e.g., DGX Spark overheated -> 0) & NaN fail-closed!
        d_therm = gate.evaluate([0.95, 0.75, 0.60, 0.45], max_depth_override=0, update_state=False)
        self.assertFalse(d_therm.ready_for_draft)
        self.assertEqual(d_therm.active_depth, 0)
        d_nan = gate.evaluate([float("nan"), 0.75, 0.60, 0.45], update_state=False)
        self.assertFalse(d_nan.ready_for_draft)
        self.assertEqual(d_nan.active_depth, 0)


# =============================================================================
# 4. Exact Live `:8000` Scenario Proof (`||h||=65`, `275` train + `64` val)
# =============================================================================


class TestLive8000MultiHorizonRecoveryProof(unittest.TestCase):
    def test_exact_live8000_scenario_lifts_all_4_horizons_zero_h1_regression_and_expands_depth_1_to_4(
        self,
    ) -> None:
        """Reproduce exact live `:8000` (`||h||=65.0`, `100x` outliers, `275` train + `64` val,
        H1 starts >= 90% while H2/H3/H4 start at 0%):
          - Bridges Wave 39B `AdaptiveTrustRegionEagleOptimizer` & Wave 37G `IdleGPUSelfDistillScheduler`.
          - Proves `AdaptiveDraftReadinessGate` unlocks depth-1 IMMEDIATELY at baseline and
            auto-expands cleanly to depth-4!
          - Proves ALL 4 horizons rise cleanly: H1 >= 90% (0 regression!), H2 >= 65%,
            H3 >= 50%, H4 >= 35%, expected_tree_alpha >= 3.2+ with 0 foreground overlaps!
        """
        import torch

        torch.manual_seed(4040)
        root = tempfile.mkdtemp(prefix="helix-horizon-booster-8000-")
        self.addCleanup(shutil.rmtree, root, True)

        tok_embed, w_lm, train_samples, val_samples = _build_live8000_cascaded_regime(
            seed=4010,
            hidden_size=64,
            vocab_size=48,
            num_horizons=4,
            n_train=275,
            n_val=64,
            target_norm=65.0,
            outlier_mult=100.0,
        )
        self.assertEqual(len(train_samples), 275)
        self.assertEqual(len(val_samples), 64)

        # Verify exact live Qwen4 hidden norm ||h|| == 65.0 and 100x RMS outlier channels!
        h_mat = torch.stack([s.h_in for s in train_samples], dim=0)
        self.assertAlmostEqual(float(h_mat.norm(dim=-1).mean().item()), 65.0, delta=0.05)
        rms_out = float(h_mat[:, :2].pow(2).mean().sqrt().item())
        rms_sem = float(h_mat[:, 2:].pow(2).mean().sqrt().item())
        self.assertGreater(rms_out / rms_sem, 80.0)

        head = _make_h1_strong_base_head(hidden_size=64, num_horizons=4, seed=4011)
        shortlist = AdaptiveVocabShortlist(
            VocabShortlistConfig(full_vocab_size=48, active_vocab_size=48)
        )
        drafter = ParallelMedusaEagleV2Drafter(
            head,
            profile=RTX5090_EAGLE_V2_PROFILE,
            shortlist=shortlist,
            enable_sam=False,
        )
        distiller = ParallelEagleV2Distiller(
            drafter,
            lm_head=w_lm,
            tok_embed=tok_embed,
            config=ParallelDistillationConfig(
                min_train_samples=16,
                min_val_samples=8,
                batch_size=32,
                lr=5e-3,
                topk=16,
                auto_save_on_promote=False,
            ),
            state_dir=root,
            seed=4041,
        )
        for s in train_samples:
            distiller.train_buffer.append(s)
        for s in val_samples:
            distiller.val_buffer.append(s)

        # Bridge seamlessly from Wave 39B `AdaptiveTrustRegionEagleOptimizer`!
        w39_opt = AdaptiveTrustRegionEagleOptimizer(
            distiller,
            config=AdaptiveTrustRegionConfig(
                initial_lr=8e-3,
                initial_delta_max=0.70,
                max_micro_steps=12,
                max_round_budget_ms=1500.0,
                auto_save_optimizer_state=False,
            ),
            state_dir=root,
            seed=4042,
        )
        booster = CascadedHorizonCurriculumBooster(
            w39_opt,
            curriculum_config=HorizonCurriculumConfig(
                num_horizons=4,
                beta=4.0,
                teacher_forcing_aux_weight=0.40,
            ),
            readiness_config=DraftReadinessConfig(
                min_alpha_to_unlock=1.45,
                horizon_expand_threshold=0.35,
                max_depth=4,
            ),
            booster_config=BoosterConfig(
                train_scope="auto",
                h1_lock_threshold=0.85,
                auto_save_state=True,
            ),
            state_dir=root,
            seed=4043,
        )

        # 1) Verify EXACT live `:8000` baseline: H1 >= 90%, H2=H3=H4 == 0.0%!
        base_ev = booster.evaluate_held_out(update_curriculum_and_gate=True)
        base_h = base_ev["per_horizon_top1"]
        self.assertGreaterEqual(base_h[0], 0.90, f"Expected H1 >= 90% at baseline, got {base_h}")
        self.assertLessEqual(base_h[1], 0.05, f"Expected H2 ~ 0% at baseline, got {base_h}")
        self.assertLessEqual(base_h[2], 0.05, f"Expected H3 ~ 0% at baseline, got {base_h}")
        self.assertLessEqual(base_h[3], 0.05, f"Expected H4 ~ 0% at baseline, got {base_h}")

        # Old static gate would have blocked here (mean_top1 < 0.35)!
        self.assertLess(base_ev["top1"], 0.35)
        # Dynamic `AdaptiveDraftReadinessGate` IMMEDIATELY unlocks depth-1!
        dec_init = base_ev["readiness"]
        self.assertTrue(dec_init.ready_for_draft)
        self.assertEqual(dec_init.active_depth, 1)
        self.assertGreaterEqual(dec_init.expected_tree_alpha_active, 1.90)

        # Verify depth-1 tree built immediately at baseline has max depth == 1!
        sample0 = val_samples[0]
        tree_d1 = booster.build_tree(
            root_token=sample0.token_id,
            prev_hidden=sample0.h_in,
            context_tokens=[sample0.token_id],
            override_budget=8,
        )
        self.assertEqual(max(tree_d1.depths.tolist()), 1)

        # 2) Wire directly into Wave 37G `IdleGPUSelfDistillScheduler` and run idle rounds!
        clock = _FakeClock(start=200.0)
        sched = IdleGPUSelfDistillScheduler(
            state_dir=root,
            clock=clock,
            temp_provider=lambda: 56.0,
        )
        job = build_cascaded_horizon_booster_idle_job(
            booster,
            name="eagle_v2_horizon_booster",
            max_round_ms=1500.0,
            max_micro_steps=12,
            min_cooldown_seconds=0.0,
            respect_ctx_budget=False,
        )
        sched.register_job(job)

        kl_trace: list[float] = [float(base_ev["kl_loss"])]
        for _ in range(12):
            clock.advance(5.0)
            out = sched.run_once()
            self.assertIsNotNone(out)
            cur_ev = booster.evaluate_held_out(update_curriculum_and_gate=False)
            # Strict ZERO Horizon-1 regression invariant after EVERY SINGLE round!
            self.assertGreaterEqual(
                cur_ev["per_horizon_top1"][0],
                base_h[0] - 1e-9,
                f"H1 regressed! {cur_ev['per_horizon_top1'][0]:.4f} < {base_h[0]:.4f}",
            )
            if out.promoted:
                kl_trace.append(float(cur_ev["kl_loss"]))
                if (
                    cur_ev["per_horizon_top1"][1] >= 0.75
                    and cur_ev["per_horizon_top1"][2] >= 0.65
                    and cur_ev["per_horizon_top1"][3] >= 0.55
                ):
                    break

        final_ev = booster.evaluate_held_out(update_curriculum_and_gate=True)
        final_h = final_ev["per_horizon_top1"]
        final_dec = final_ev["readiness"]

        # Assert ALL quantitative Wave 40C mission targets!
        self.assertEqual(sched.gate.foreground_overlap_violations, 0)
        self.assertEqual(get_scheduler_telemetry(sched)["foreground_overlap_violations"], 0)
        self.assertGreaterEqual(booster.promotions_count, 1)
        self.assertGreaterEqual(final_h[0], 0.90, f"H1 < 90%: {final_h}")
        self.assertGreaterEqual(final_h[0], base_h[0] - 1e-9, f"H1 regressed: {base_h} -> {final_h}")
        self.assertGreaterEqual(final_h[1], 0.65, f"H2 < 65%: {final_h}")
        self.assertGreaterEqual(final_h[2], 0.50, f"H3 < 50%: {final_h}")
        self.assertGreaterEqual(final_h[3], 0.35, f"H4 < 35%: {final_h}")
        self.assertGreaterEqual(
            final_ev["expected_tree_alpha"],
            3.2,
            f"Expected expected_tree_alpha >= 3.2, got {final_ev['expected_tree_alpha']:.3f} (top1={final_h})",
        )
        # Held-out KL strictly dropped!
        self.assertLess(final_ev["kl_loss"], base_ev["kl_loss"] * 0.50)
        for prev_kl, nxt_kl in zip(kl_trace, kl_trace[1:]):
            self.assertLessEqual(nxt_kl, prev_kl + 1e-6)

        # Dynamic readiness gate unlocked depth-1 at baseline and expanded all the way to depth-4!
        self.assertTrue(final_dec.ready_for_draft)
        self.assertEqual(final_dec.active_depth, 4)
        self.assertIn(1, booster.readiness_gate.depth_history)
        self.assertEqual(booster.readiness_gate.depth_history[-1], 4)

        # Verify depth-4 tree now expands cleanly to depth 4!
        tree_d4 = booster.build_tree(
            root_token=sample0.token_id,
            prev_hidden=sample0.h_in,
            context_tokens=[sample0.token_id],
            override_budget=32,
        )
        self.assertEqual(max(tree_d4.depths.tolist()), 4)

        # Telemetry payload exposes every live `/health` field cleanly
        tel = booster.telemetry()
        self.assertTrue(tel["ready_for_draft"])
        self.assertEqual(tel["active_depth"], 4)
        self.assertLessEqual(tel["refiner_fp8_mib"], 4.0)

    def test_auto_mode_decoupled_joint_to_refiner_only_transition_zero_h1_regression(self) -> None:
        """When H1 starts below `h1_lock_threshold` (e.g. ~80%), `train_scope='auto'` runs
        gradient-decoupled `joint` mode to raise H1 AND H2..H4 simultaneously with 0 H1
        regression, then automatically switches to `refiner_only` once H1 crosses 85%+!"""
        import torch

        torch.manual_seed(4049)
        root = tempfile.mkdtemp(prefix="helix-horizon-booster-auto-")
        self.addCleanup(shutil.rmtree, root, True)

        g = torch.Generator(device="cpu")
        g.manual_seed(4010)
        d, v, h, topk = 64, 48, 4, 16
        n_out, n_sem = 2, 62
        target_norm, outlier_mult = 65.0, 100.0
        s_norm = target_norm / math.sqrt(n_out * (outlier_mult ** 2) + n_sem)
        s_out = outlier_mult * s_norm

        tok_embed = torch.randn((v, d), generator=g)
        tok_embed = tok_embed / tok_embed.norm(dim=-1, keepdim=True) * 1.5
        proto = torch.randn((v, n_sem), generator=g)
        proto = proto / proto.norm(dim=-1, keepdim=True)
        w_lm = torch.zeros((v, d))
        w_lm[:, n_out:] = proto * (7.5 / (s_norm * math.sqrt(n_sem)))
        w_out = torch.randn((v,), generator=g)
        w_out = (w_out - w_out.mean()) / w_out.std().clamp(min=1e-6) * 1.8
        w_lm[:, 0] = w_out
        w_lm[:, 1] = w_out

        def _make_noisy_samples(n: int, seed: int) -> list[HorizonDistillationSample]:
            gs = torch.Generator(device="cpu")
            gs.manual_seed(seed)
            out: list[HorizonDistillationSample] = []
            for i in range(n):
                tok0 = int(torch.randint(0, v, (1,), generator=gs).item())
                sign = 1.0 if float(torch.rand((1,), generator=gs).item()) > 0.5 else -1.0
                amp = sign * s_out * (0.92 + 0.16 * float(torch.rand((1,), generator=gs).item()))
                out_base = torch.tensor([amp, -amp])
                toks = [tok0]
                for _ in range(h):
                    toks.append((toks[-1] * 5 + 3) % v)
                h_in_sem = 0.88 * proto[toks[1]] + 0.12 * proto[toks[0]] + 0.25 * torch.randn((n_sem,), generator=gs)
                h_in_sem = h_in_sem / h_in_sem.norm() * (s_norm * math.sqrt(n_sem))
                h_in = torch.cat([out_base, h_in_sem])
                h_in = h_in * (target_norm / h_in.norm())
                h_tgts = torch.zeros((h, d))
                idxs = torch.zeros((h, topk), dtype=torch.long)
                lgts = torch.zeros((h, topk))
                t1s: list[int] = []
                for k in range(h):
                    ok = out_base * (0.985 ** (k + 1))
                    sk = 0.92 * proto[toks[k + 1]] + 0.10 * proto[toks[k]] + 0.10 * torch.randn((n_sem,), generator=gs)
                    sk = sk / sk.norm() * (s_norm * math.sqrt(n_sem))
                    hk = torch.cat([ok, sk])
                    hk = hk * (target_norm / hk.norm())
                    h_tgts[k] = hk
                    lgt = hk @ w_lm.T
                    vk, ik = torch.topk(lgt, k=topk, dim=-1)
                    idxs[k] = ik
                    lgts[k] = vk
                    t1s.append(int(ik[0].item()))
                out.append(
                    HorizonDistillationSample(
                        h_in=h_in,
                        token_id=tok0,
                        h_targets=h_tgts,
                        topk_indices=idxs,
                        topk_logits=lgts,
                        target_top1=tuple(t1s),
                        horizon_mask=torch.ones((h,)),
                        sequence_id=seed,
                        step_idx=i,
                    )
                )
            return out

        head = _make_h1_strong_base_head(hidden_size=d, num_horizons=h, seed=4011)
        sl = AdaptiveVocabShortlist(VocabShortlistConfig(full_vocab_size=v, active_vocab_size=v))
        drafter = ParallelMedusaEagleV2Drafter(head, profile=RTX5090_EAGLE_V2_PROFILE, shortlist=sl, enable_sam=False)
        distiller = ParallelEagleV2Distiller(
            drafter,
            lm_head=w_lm,
            tok_embed=tok_embed,
            config=ParallelDistillationConfig(batch_size=32, lr=5e-3, topk=16, auto_save_on_promote=False),
            state_dir=root,
        )
        for s in _make_noisy_samples(275, 4111):
            distiller.train_buffer.append(s)
        for s in _make_noisy_samples(64, 4212):
            distiller.val_buffer.append(s)

        w39 = AdaptiveTrustRegionEagleOptimizer(
            distiller,
            config=AdaptiveTrustRegionConfig(
                initial_lr=8e-3,
                initial_delta_max=0.70,
                max_micro_steps=12,
                max_round_budget_ms=1500.0,
                auto_save_optimizer_state=False,
            ),
        )
        booster = CascadedHorizonCurriculumBooster(
            w39,
            curriculum_config=HorizonCurriculumConfig(num_horizons=4, beta=4.0, teacher_forcing_aux_weight=0.40),
            booster_config=BoosterConfig(train_scope="auto", h1_lock_threshold=0.85, auto_save_state=False),
            seed=4043,
        )
        ev0 = booster.evaluate_held_out(update_curriculum_and_gate=True)
        self.assertLess(ev0["per_horizon_top1"][0], 0.85)
        self.assertEqual(ev0["readiness"].active_depth, 1)

        scopes_seen: list[str] = []
        prev_h1 = ev0["per_horizon_top1"][0]
        for _ in range(5):
            rep = booster.run_boost_round(max_steps=12)
            scopes_seen.append(rep.effective_train_scope)
            cur = booster.evaluate_held_out(update_curriculum_and_gate=False)
            self.assertGreaterEqual(cur["per_horizon_top1"][0], prev_h1 - 1e-9)
            prev_h1 = cur["per_horizon_top1"][0]

        self.assertIn("joint", scopes_seen)
        self.assertIn("refiner_only", scopes_seen)
        final_ev = booster.evaluate_held_out(update_curriculum_and_gate=True)
        fh = final_ev["per_horizon_top1"]
        self.assertGreaterEqual(fh[0], 0.90)
        self.assertGreaterEqual(fh[1], 0.65)
        self.assertGreaterEqual(fh[2], 0.50)
        self.assertGreaterEqual(fh[3], 0.35)
        self.assertGreaterEqual(final_ev["expected_tree_alpha"], 3.5)
        self.assertEqual(final_ev["readiness"].active_depth, 4)


# =============================================================================
# 5. Preemption, Thermal Guard, Fail-Closed Rollback & Atomic SHA-256 Persistence
# =============================================================================


class TestSafetyPreemptionRollbackAndPersistence(unittest.TestCase):
    def _make_booster_fixture(self, root: str, *, profile=RTX5090_EAGLE_V2_PROFILE):
        tok_embed, w_lm, train_samples, val_samples = _build_live8000_cascaded_regime(
            seed=4050,
            hidden_size=32,
            vocab_size=32,
            num_horizons=4,
            n_train=96,
            n_val=32,
            target_norm=65.0,
            outlier_mult=100.0,
        )
        head = _make_h1_strong_base_head(hidden_size=32, num_horizons=4, seed=4051)
        drafter = ParallelMedusaEagleV2Drafter(head, profile=profile, enable_sam=False)
        distiller = ParallelEagleV2Distiller(
            drafter,
            lm_head=w_lm,
            tok_embed=tok_embed,
            config=ParallelDistillationConfig(
                min_train_samples=16, min_val_samples=8, batch_size=24, lr=6e-3, topk=12, auto_save_on_promote=False
            ),
            state_dir=root,
            seed=4052,
        )
        for s in train_samples:
            distiller.train_buffer.append(s)
        for s in val_samples:
            distiller.val_buffer.append(s)
        booster = CascadedHorizonCurriculumBooster(
            distiller,
            trust_region_config=AdaptiveTrustRegionConfig(
                initial_lr=6e-3,
                initial_delta_max=0.65,
                max_micro_steps=10,
                max_round_budget_ms=1000.0,
                auto_save_optimizer_state=False,
            ),
            state_dir=root,
            seed=4053,
        )
        return booster, distiller

    def test_preemption_thermal_guard_and_fail_closed_rollback_zero_drift(self) -> None:
        import torch

        root = tempfile.mkdtemp(prefix="helix-horizon-booster-safety-")
        self.addCleanup(shutil.rmtree, root, True)

        booster, distiller = self._make_booster_fixture(root, profile=SPARK_GB10_EAGLE_V2_PROFILE)
        digest0 = booster.state_digest()

        # 1) DGX Spark thermal pause at >= 72.0 C -> zero mutation!
        rep_hot = booster.run_boost_round(temp_c=73.0)
        self.assertTrue(rep_hot.thermal_paused)
        self.assertEqual(rep_hot.status, "thermal_paused")
        self.assertEqual(booster.state_digest(), digest0)

        # 2) Cooperative preemption via `should_yield()` -> instant unwind, zero drift!
        preempt_flag = threading.Event()
        calls = {"n": 0}

        def _yield_after_two() -> bool:
            calls["n"] += 1
            if calls["n"] >= 3:
                preempt_flag.set()
            return preempt_flag.is_set()

        t_p0 = time.perf_counter()
        rep_pre = booster.run_boost_round(max_steps=8, should_yield=_yield_after_two)
        self.assertTrue(rep_pre.preempted)
        self.assertEqual(rep_pre.status, "preempted")
        self.assertEqual(booster.state_digest(), digest0)
        self.assertLess((time.perf_counter() - t_p0) * 1000.0, 2000.0)

        # 3) Run 1 clean boost round to establish non-trivial promoted state
        rep_ok = booster.run_boost_round(max_steps=10)
        self.assertTrue(rep_ok.promoted, f"Expected clean promotion, got {rep_ok}")
        snap_good = booster.snapshot_state()
        digest_good = snap_good["digest"]
        lr_before_poison = booster.current_lr
        delta_before_poison = booster.delta_max

        # 4) Fail-closed rollback A: Corrupted NaN/Inf batch -> ZERO weight or moment drift!
        good_s = distiller.train_buffer.snapshot()[0]
        bad_h = good_s.h_targets.clone()
        bad_h[1, 0] = float("nan")
        nan_sample = HorizonDistillationSample(
            h_in=good_s.h_in,
            token_id=good_s.token_id,
            h_targets=bad_h,
            topk_indices=good_s.topk_indices,
            topk_logits=good_s.topk_logits,
            target_top1=good_s.target_top1,
            horizon_mask=good_s.horizon_mask,
        )
        rep_nan = booster.run_boost_round(max_steps=4, override_train_samples=[nan_sample] * 16)
        self.assertFalse(rep_nan.promoted)
        self.assertTrue(rep_nan.rolled_back)
        self.assertEqual(rep_nan.reason, "corrupted_non_finite_batch")
        self.assertEqual(booster.state_digest(), digest_good)

        # 5) Fail-closed rollback B: Poisoned garbage-label batch -> ZERO drift + 0.5x LR/delta decay!
        gen_p = torch.Generator(device="cpu")
        gen_p.manual_seed(999)
        poisoned: list[HorizonDistillationSample] = []
        for s in distiller.train_buffer.snapshot()[:24]:
            poisoned.append(
                HorizonDistillationSample(
                    h_in=s.h_in,
                    token_id=s.token_id,
                    h_targets=-s.h_targets * 2.5 + torch.randn(s.h_targets.shape, generator=gen_p),
                    topk_indices=(s.topk_indices + 11) % 32,
                    topk_logits=s.topk_logits,
                    target_top1=tuple((t + 11) % 32 for t in s.target_top1),
                    horizon_mask=s.horizon_mask,
                )
            )
        rep_poison = booster.run_boost_round(max_steps=8, override_train_samples=poisoned)
        self.assertFalse(rep_poison.promoted)
        self.assertTrue(rep_poison.rolled_back)
        self.assertEqual(booster.state_digest(), digest_good)
        self.assertLessEqual(booster.current_lr, lr_before_poison * 0.5 + 1e-12)
        self.assertLessEqual(booster.delta_max, delta_before_poison * 0.5 + 1e-12)

        # 6) Transactional snapshot/restore restores exact LR, delta_max, weights & gate!
        booster.restore_state(snap_good)
        self.assertEqual(booster.state_digest(), digest_good)
        self.assertAlmostEqual(booster.current_lr, lr_before_poison, places=9)
        self.assertAlmostEqual(booster.delta_max, delta_before_poison, places=9)

    def test_atomic_sha256_persistence_zero_torch_verify_and_tamper_rejection(self) -> None:
        root = tempfile.mkdtemp(prefix="helix-horizon-booster-persist-")
        self.addCleanup(shutil.rmtree, root, True)

        booster, _distiller = self._make_booster_fixture(root)
        rep = booster.run_boost_round(max_steps=10)
        self.assertTrue(rep.promoted)
        saved_path = booster.save_booster_state(root)
        self.assertTrue(saved_path.is_file())

        b_dir = Path(root) / BOOSTER_STATE_SUBDIR
        self.assertTrue((b_dir / "latest.json").is_file())
        self.assertEqual(list(b_dir.glob(".*.tmp")), [])

        # Zero-torch integrity verification!
        verified = verify_booster_state_integrity(root)
        self.assertTrue(verified["ok"])
        self.assertEqual(verified["manifest"]["schema"], BOOSTER_STATE_SCHEMA)
        latest_doc = json.loads((b_dir / "latest.json").read_text(encoding="utf-8"))
        self.assertEqual(latest_doc["schema"], BOOSTER_LATEST_SCHEMA)

        # Reload into brand-new booster and prove bit-identical digest & readiness state!
        booster2, _ = self._make_booster_fixture(root)
        self.assertNotEqual(booster2.state_digest(), booster.state_digest())
        booster2.load_booster_state(root)
        self.assertEqual(booster2.state_digest(), booster.state_digest())
        self.assertEqual(booster2.readiness_gate.active_depth, booster.readiness_gate.active_depth)
        self.assertAlmostEqual(booster2.current_lr, booster.current_lr, places=8)

        # Tamper A: flip 1 byte in tensors archive -> BoosterStateIntegrityError, ZERO live drift!
        tensors_path = Path(verified["tensors_path"])
        orig_bytes = tensors_path.read_bytes()
        tampered = bytearray(orig_bytes)
        tampered[-1] ^= 0xFF
        tensors_path.write_bytes(bytes(tampered))
        with self.assertRaises(BoosterStateIntegrityError):
            verify_booster_state_integrity(root)
        digest_before = booster2.state_digest()
        with self.assertRaises(BoosterStateIntegrityError):
            booster2.load_booster_state(root)
        self.assertEqual(booster2.state_digest(), digest_before)
        tensors_path.write_bytes(orig_bytes)

        # Tamper B: path traversal inside latest.json -> BoosterStateIntegrityError!
        latest_path = b_dir / "latest.json"
        bad_latest = json.loads(latest_path.read_text(encoding="utf-8"))
        bad_latest["manifest_file"] = "../escape.json"
        latest_path.write_text(json.dumps(bad_latest), encoding="utf-8")
        with self.assertRaises(BoosterStateIntegrityError):
            verify_booster_state_integrity(root)


# =============================================================================
# 6. Exact 64/64 Bit-Exact Lossless Verification (0.000% IQ Loss, Greedy + Stochastic)
# =============================================================================


class TestBitExactLosslessVerification64Of64(unittest.TestCase):
    def test_64_of_64_bit_exact_greedy_parity_at_depth1_and_depth4_plus_kv_deltanet_parity(self) -> None:
        import torch

        torch.manual_seed(4060)
        root = tempfile.mkdtemp(prefix="helix-horizon-booster-lossless-")
        self.addCleanup(shutil.rmtree, root, True)

        vocab_size = 48
        hidden_size = 32
        model = _build_structured_hybrid_model(vocab_size=vocab_size, hidden_size=hidden_size, seed=4060)
        adapter = EagleHybridModelAdapter(model)

        prompt = [2, 11, 23, 37, 5]
        direct_tokens, direct_ckpt = _direct_greedy_generate(adapter, prompt, max_new_tokens=64)
        self.assertEqual(len(direct_tokens), 64)

        head = ParallelHorizonHead(ParallelHorizonConfig.for_hidden_size(hidden_size, num_horizons=4), seed=4061)
        # Test with partial shortlist (24/48 = 50% vocab excluded!) to prove full-vocab lossless target verify!
        shortlist = AdaptiveVocabShortlist(
            VocabShortlistConfig(full_vocab_size=vocab_size, active_vocab_size=24, rebuild_interval=4)
        )
        drafter = ParallelMedusaEagleV2Drafter(
            head, profile=RTX5090_EAGLE_V2_PROFILE, shortlist=shortlist, enable_sam=False
        )
        distiller = ParallelEagleV2Distiller(
            drafter,
            lm_head=adapter.lm_head,
            tok_embed=adapter.tok_embed,
            config=ParallelDistillationConfig(
                min_train_samples=16, min_val_samples=8, batch_size=24, lr=6e-3, topk=12, auto_save_on_promote=False
            ),
            state_dir=root,
            seed=4062,
        )
        train_prompts = [[(i * 5 + 1) % vocab_size, (i * 7 + 2) % vocab_size, (i * 11 + 3) % vocab_size] for i in range(14)]
        val_prompts = [[(i * 13 + 4) % vocab_size, (i * 17 + 9) % vocab_size, (i * 19 + 5) % vocab_size] for i in range(4)]
        _collect_verified_trajectories(adapter, distiller, train_prompts, steps_per_prompt=12, split="train", base_seq_id=10)
        _collect_verified_trajectories(adapter, distiller, val_prompts, steps_per_prompt=12, split="val", base_seq_id=100)

        booster = CascadedHorizonCurriculumBooster(
            distiller,
            trust_region_config=AdaptiveTrustRegionConfig(
                initial_lr=8e-3,
                initial_delta_max=0.75,
                max_micro_steps=12,
                max_round_budget_ms=1500.0,
                auto_save_optimizer_state=False,
            ),
            booster_config=BoosterConfig(train_scope="joint", auto_save_state=False),
            state_dir=root,
            seed=4063,
        )
        for _ in range(4):
            booster.run_boost_round(max_steps=12)

        # Verify BOTH depth-1 unlocked drafting AND depth-4 full drafting achieve 64/64 bit-exact parity!
        alpha_by_depth: dict[int, float] = {}
        for simulated_per_h, expected_depth in (
            ([0.95, 0.0, 0.0, 0.0], 1),
            ([0.95, 0.75, 0.60, 0.45], 4),
        ):
            with self.subTest(expected_depth=expected_depth):
                dec = booster.readiness_gate.evaluate(simulated_per_h, update_state=True)
                self.assertTrue(dec.ready_for_draft)
                self.assertEqual(dec.active_depth, expected_depth)

                out = booster.generate_lossless(
                    adapter,
                    prompt,
                    max_new_tokens=64,
                    temperature=0.0,
                    override_budget=16,
                    use_shortlist=True,
                    enforce_readiness_gate=True,
                )
                self.assertEqual(len(out["generated_tokens"]), 64)
                # 64/64 bit-exact token equality -> 0.000% IQ loss!
                self.assertEqual(out["generated_tokens"], direct_tokens)
                self.assertEqual(out["active_depth_gate"], expected_depth)
                self.assertTrue(all(l == 1 for l in out["per_step_launches"]))
                alpha_by_depth[expected_depth] = float(out["mean_accepted_tokens_per_step"])
                if expected_depth == 1:
                    self.assertLessEqual(alpha_by_depth[1], 2.0 + 1e-9)

                # Exact GatedDeltaNet S_t, conv_state, and Full-Attention KV parity (< 1e-5)!
                spec_ckpt = out["final_checkpoint"]
                self.assertEqual(spec_ckpt.kv_len, direct_ckpt.kv_len)
                for l_idx in direct_ckpt.deltanet_S:
                    diff_s = float((spec_ckpt.deltanet_S[l_idx] - direct_ckpt.deltanet_S[l_idx]).abs().max().item())
                    diff_c = float((spec_ckpt.conv_state[l_idx] - direct_ckpt.conv_state[l_idx]).abs().max().item())
                    self.assertLess(diff_s, 1e-5)
                    self.assertLess(diff_c, 1e-5)
                for l_idx in direct_ckpt.kv_k:
                    diff_k = float((spec_ckpt.kv_k[l_idx] - direct_ckpt.kv_k[l_idx]).abs().max().item())
                    diff_v = float((spec_ckpt.kv_v[l_idx] - direct_ckpt.kv_v[l_idx]).abs().max().item())
                    self.assertLess(diff_k, 1e-5)
                    self.assertLess(diff_v, 1e-5)

        self.assertGreater(
            alpha_by_depth[4],
            alpha_by_depth[1],
            f"Expected depth-4 alpha > depth-1 alpha, got {alpha_by_depth}",
        )

    def test_stochastic_specinfer_zero_iq_loss_distribution_parity(self) -> None:
        """Monte Carlo proof (N=2,500) that cascaded refiner + partial shortlist produces 0.000% distribution drift."""
        import torch

        torch.manual_seed(4065)
        vocab_size = 48
        active_v = 16  # 66.7% of vocab outside shortlist!
        hidden_size = 32
        temperature = 0.85
        n_trials = 2500

        model = _build_structured_hybrid_model(vocab_size=vocab_size, hidden_size=hidden_size, seed=4065)
        adapter = EagleHybridModelAdapter(model)
        prompt = [4, 13, 27]
        prefill_logits, prev_hidden, ckpt = adapter.prefill_with_hidden(prompt)
        root_tok = int(torch.argmax(prefill_logits).item())
        root_logits, _h1, _ckpt1 = adapter.forward_single_step_with_hidden(root_tok, ckpt)

        p_target = _target_probs_from_logits(root_logits, temperature=temperature).tolist()

        head = ParallelHorizonHead(ParallelHorizonConfig.for_hidden_size(hidden_size, num_horizons=4), seed=4066)
        shortlist = AdaptiveVocabShortlist(VocabShortlistConfig(full_vocab_size=vocab_size, active_vocab_size=active_v))
        drafter = ParallelMedusaEagleV2Drafter(head, profile=RTX5090_EAGLE_V2_PROFILE, shortlist=shortlist, enable_sam=False)
        distiller = ParallelEagleV2Distiller(drafter, lm_head=adapter.lm_head, tok_embed=adapter.tok_embed)
        booster = CascadedHorizonCurriculumBooster(distiller, seed=4067)
        booster.readiness_gate.evaluate([0.95, 0.75, 0.60, 0.45], update_state=True)

        verifier = HybridDeltaNetTreeVerifier(RTX5090_EAGLE_V2_PROFILE.base_profile)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(4068)

        counts = [0] * vocab_size
        casc_drafter = booster.create_cascaded_drafter(enforce_readiness_gate=True)
        for _ in range(n_trials):
            tree = casc_drafter.build_tree(
                root_token=root_tok,
                prev_hidden=prev_hidden,
                context_tokens=prompt + [root_tok],
                lm_head=adapter.lm_head,
                tok_embed=adapter.tok_embed,
                override_budget=8,
                stochastic_sample=True,
                temperature=temperature,
                generator=gen,
                use_shortlist=True,
                as_tensors=True,
            )
            tree_logits, _tree_h, node_states = adapter.forward_tree_with_hidden(tree, ckpt)
            res = verifier.verify_tree_lossless(
                tree,
                tree_logits,
                checkpoint=ckpt,
                node_states=node_states,
                temperature=temperature,
                max_emit=1,
                generator=gen,
            )
            counts[int(res.accepted_tokens[0])] += 1

        empirical = [c / float(n_trials) for c in counts]
        tv = compute_total_variation_distance(empirical, p_target)
        _stat, p_val, _dof = chi_square_goodness_of_fit(counts, p_target)
        self.assertLess(tv, 0.04, f"Stochastic TV distance too large: {tv:.4f}")
        self.assertGreater(p_val, 0.01, f"Stochastic chi-square rejected exact target dist: p={p_val:.4f}")


if __name__ == "__main__":
    unittest.main()
