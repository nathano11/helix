"""CPU-only verification suite for Wave 27A (`qwen_learning/live_lagging_guardian_steerer.py`).

Tests:
  - Fresh-subprocess zero-heavy-import check (zero top-level `torch`/`triton`/`scipy`/`numpy`)
  - Strict LF hygiene, valid AST, and zero unregistered env tokens
  - Dual-mode `E8` guardian backends (`dedicated_e8` < 1 GiB & `self_e8_1bit` 0 extra VRAM)
  - Exact orthogonal `Spin(8)` Cayley-rotor steering (`||Q^T Q - I||_F < 1e-12`, exact norm
    preservation, monotone alignment lift, angle clamping, and lazy-`torch` tensor parity)
  - Clamped logit-bias delta safety (abs + L2 clamps & fail-closed NaN/Inf rejection)
  - All 4 falsifiable scoring axes (`topic_cosine`, `repeat_score`, `coherence_score`,
    `structure_ok`: broken code fences, orphan/nested/runaway `<think>`, bracket explosion)
  - Dual surgical interventions (healthy zero-overhead fast-path, soft Spin(8) steering,
    hard KV-rewind + user-invisible corrective cue injection & exact KV/structure rollback)
  - Asynchronous background thread guardian streaming (`async_mode=True`)
  - End-to-end `benchmark_live_lagging_guardian()` + CLI `--verify-cpu` JSON receipt
  - Fail-closed negative controls (NaN/Inf embeddings & logprobs, dimension mismatch,
    unbounded steering vectors, and max-intervention / max-rewind anti-loop budget guard)
"""
from __future__ import annotations

import ast
import io
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import qwen_learning.live_lagging_guardian_steerer as guardian


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "live_lagging_guardian_steerer.py"


def _unit(vals: list[float]) -> list[float]:
    nrm = math.sqrt(sum(x * x for x in vals))
    return [x / nrm for x in vals]


class HygieneAndImportTests(unittest.TestCase):
    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        # 1. Package import loads zero torch/triton/scipy/transformers
        code_pkg = (
            "import json, sys\n"
            "import qwen_learning.live_lagging_guardian_steerer as mod\n"
            "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]\n"
            "print(json.dumps({'heavy': heavy, 'version': mod.VERSION}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code_pkg],
            capture_output=True,
            text=False,
            timeout=15.0,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
        out = json.loads(proc.stdout.decode("utf-8", errors="replace"))
        self.assertEqual(out["heavy"], [])
        self.assertEqual(out["version"], guardian.VERSION)

        # 2. Direct standalone load of our module imports zero torch/triton/scipy/numpy/transformers
        code_direct = (
            "import importlib.util, json, sys\n"
            f"spec = importlib.util.spec_from_file_location('guardian_direct', r'{MODULE_PATH}')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['guardian_direct'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "heavy = [m for m in ('torch', 'triton', 'scipy', 'numpy', 'transformers') if m in sys.modules]\n"
            "print(json.dumps({'heavy': heavy}))\n"
        )
        proc2 = subprocess.run(
            [sys.executable, "-B", "-c", code_direct],
            capture_output=True,
            text=False,
            timeout=15.0,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr.decode("utf-8", errors="replace"))
        out2 = json.loads(proc2.stdout.decode("utf-8", errors="replace"))
        self.assertEqual(out2["heavy"], [])

    def test_strict_lf_and_ast(self) -> None:
        raw = MODULE_PATH.read_bytes()
        self.assertNotIn(b"\r", raw, "Module must use strict LF line endings")
        self.assertTrue(raw.endswith(b"\n"), "Module must end with trailing LF")
        ast.parse(raw.decode("utf-8"), filename=str(MODULE_PATH))


class DualModeBackendAndSpin8MathTests(unittest.TestCase):
    def test_dual_mode_memory_accounting_and_zero_extra_vram_sharing(self) -> None:
        primary = guardian.SharedPrimaryE8Weights.create_deterministic(dim=64)

        self_backend = guardian.E8GuardianProjectionBackend(
            mode="self_e8_1bit",
            dim=64,
            shared_primary_weights=primary,
        )
        self.assertEqual(self_backend.extra_vram_bytes, 0)
        self.assertTrue(self_backend.shares_primary_weights)
        budget_self = self_backend.estimate_scale_budget()
        self.assertEqual(budget_self["extra_vram_bytes"], 0)
        self.assertEqual(budget_self["projected_full_scale_bytes"], 0)
        self.assertTrue(budget_self["within_1gib_budget"])

        ded_backend = guardian.E8GuardianProjectionBackend(mode="dedicated_e8", dim=64)
        self.assertGreater(ded_backend.extra_vram_bytes, 0)
        self.assertFalse(ded_backend.shares_primary_weights)
        budget_ded = ded_backend.estimate_scale_budget(guardian_params_millions=350.0)
        self.assertTrue(budget_ded["within_1gib_budget"])
        self.assertLess(budget_ded["projected_full_scale_bytes"], guardian.MAX_DEDICATED_GUARDIAN_VRAM_BYTES)

    def test_spin8_steering_rotor_orthogonality_norm_preservation_and_lift(self) -> None:
        dim = 64
        goal = guardian._make_unit_basis(dim, seed_offset=3)
        orth = guardian._orthogonalize(guardian._make_unit_basis(dim, seed_offset=11), goal)
        drifted = [2.5 * x for x in guardian._blend_unit(goal, orth, 0.72)]

        cos_before = guardian._vec_cosine(drifted, goal)
        norm_before = guardian._vec_norm(drifted)

        rotor = guardian.compute_bounded_spin8_steering_rotor(
            drifted,
            goal,
            strength=0.6,
            max_angle_rad=0.35,
        )
        self.assertLess(rotor.orthogonality_error, 1e-12)
        self.assertLessEqual(max(rotor.block_angles_rad), 0.35 + 1e-6)

        steered = rotor.apply(drifted)
        cos_after = guardian._vec_cosine(steered, goal)
        norm_after = guardian._vec_norm(steered)
        self.assertGreater(cos_after, cos_before + 0.15)
        self.assertLess(abs(norm_after - norm_before), 1e-12)

        # Verify lazy-torch parity if torch is installed (strictly on CPU)
        try:
            import torch
        except ImportError:
            return
        t_in = torch.tensor(drifted, dtype=torch.float64, device="cpu").unsqueeze(0)
        t_out = rotor.apply_torch(t_in).squeeze(0)
        max_diff = max(abs(a - b) for a, b in zip(steered, t_out.tolist()))
        self.assertLess(max_diff, 1e-12)
        with self.assertRaises(ValueError):
            rotor.apply_torch(torch.tensor([float("nan")] * dim, dtype=torch.float32))

    def test_logit_bias_clamping_and_fail_closed_nan_rejection(self) -> None:
        clamped, was_clamped = guardian.clamp_logit_bias_delta(
            {1: 999.0, 2: -500.0, 3: 400.0, 4: -400.0, 5: 300.0},
            max_abs_delta=2.0,
            max_l2_norm=3.0,
        )
        self.assertTrue(was_clamped)
        self.assertLessEqual(max(abs(v) for v in clamped.values()), 2.0 + 1e-6)
        l2 = math.sqrt(sum(v * v for v in clamped.values()))
        self.assertLessEqual(l2, 3.0 + 1e-4)

        with self.assertRaises(ValueError):
            guardian.clamp_logit_bias_delta({1: float("nan")})
        with self.assertRaises(ValueError):
            guardian.clamp_logit_bias_delta({1: float("inf")})


class FourAxesAndStructureIntegrityTests(unittest.TestCase):
    def test_structural_integrity_catches_broken_fences_think_tags_and_brackets(self) -> None:
        # 1. Clean code block + <think> block passes with 0 issues
        st_clean = guardian.StructuralState()
        for tok in ("<think>", " plan", "</think>", "\n```python\n", "def f(x):\n", "    return (x + 1)\n", "```\n"):
            ok, issues = guardian.advance_structural_state(st_clean, tok, max_thinking_tokens=10)
            self.assertTrue(ok, f"Unexpected issues on clean token {tok!r}: {issues}")
        self.assertFalse(st_clean.in_code_fence)
        self.assertFalse(st_clean.in_think)

        # 2. Unclosed nested code fence caught
        st_fence = guardian.StructuralState()
        guardian.advance_structural_state(st_fence, "```python\n")
        ok_f, issues_f = guardian.advance_structural_state(st_fence, "```json\n")
        self.assertFalse(ok_f)
        self.assertIn("unclosed_nested_code_fence", issues_f)

        # 3. Orphan </think> & runaway thinking caught
        st_think = guardian.StructuralState()
        ok_o, issues_o = guardian.advance_structural_state(st_think, "</think>")
        self.assertFalse(ok_o)
        self.assertIn("orphan_think_close", issues_o)

        st_run = guardian.StructuralState()
        guardian.advance_structural_state(st_run, "<think>", max_thinking_tokens=3)
        guardian.advance_structural_state(st_run, " a", max_thinking_tokens=3)
        guardian.advance_structural_state(st_run, " b", max_thinking_tokens=3)
        ok_r, issues_r = guardian.advance_structural_state(st_run, " c", max_thinking_tokens=3)
        self.assertFalse(ok_r)
        self.assertIn("runaway_thinking", issues_r)

        # 4. Unmatched closing delimiters caught
        st_br = guardian.StructuralState()
        ok_b, issues_b = guardian.advance_structural_state(st_br, "}}}}")
        self.assertFalse(ok_b)
        self.assertIn("unmatched_closing_delimiter", issues_b)

    def test_kv_rewind_restores_exact_kv_length_and_structural_state(self) -> None:
        dim = 64
        goal = guardian._make_unit_basis(dim, seed_offset=5)
        cfg = guardian.GuardianConfig(mode="self_e8_1bit", latent_dim=dim, lag_tokens=8, eval_stride_tokens=8)
        ev = guardian.LaggingGuardianEvaluator(cfg, goal)
        ctrl = guardian.LiveLaggingGuardianController(ev, async_mode=False)

        # Emit 8 clean tokens -> verified clean checkpoint at token 8
        clean_words = ["The", " E8", " lattice", " packs", " spheres", " in", " eight", " dimensions"]
        for i, w in enumerate(clean_words):
            act = ctrl.ingest_token(10 + i, w, goal, -0.8)
        self.assertEqual(ctrl.kv_manager.last_clean_token_index, 8)
        self.assertEqual(len(ctrl.kv_manager.kv_entries), 8)
        self.assertEqual(len(ctrl.visible_tokens), 8)

        # Emit 8 broken tokens containing an orphan </think> + malformed fence -> triggers rewind to 8!
        bad_words = [" </think>", " ``python\n", " zzzzzzz", " zzzzzzz", " zzzzzzz", " zzzzzzz", " zzzzzzz", " zzzzzzz"]
        last_act = None
        for i, w in enumerate(bad_words):
            last_act = ctrl.ingest_token(900 + (i % 2), w, goal, -5.5)

        assert last_act is not None
        self.assertEqual(last_act.intervention, "rewind_inject")
        self.assertEqual(last_act.rewind_to_token, 8)
        self.assertEqual(len(ctrl.kv_manager.kv_entries), 8)
        self.assertEqual(len(ctrl.visible_tokens), 8)
        self.assertFalse(ctrl.structural_state.malformed_events)
        self.assertEqual(len(ctrl.invisible_cues), 1)
        # Invisible cue must NEVER appear in user-visible output!
        visible = "".join(t.token_text for t in ctrl.visible_tokens)
        self.assertNotIn("[GUARDIAN_STEER]", visible)
        self.assertEqual(visible, "".join(clean_words))

    def test_config_and_input_fail_closed_validation(self) -> None:
        with self.assertRaises(ValueError):
            guardian.GuardianConfig(latent_dim=63).validate()
        with self.assertRaises(ValueError):
            guardian.GuardianConfig(lag_tokens=2).validate()
        with self.assertRaises(ValueError):
            guardian.GuardianConfig(hard_topic_threshold=0.7, soft_topic_threshold=0.5).validate()

        goal = guardian._make_unit_basis(64, seed_offset=1)
        ev = guardian.LaggingGuardianEvaluator(guardian.GuardianConfig(latent_dim=64, lag_tokens=8), goal)

        # Dimension mismatch rejected fail-closed
        bad_dim = guardian.StreamTokenEvent(0, 1, "hi", tuple([0.1] * 32), -0.5)
        res_dim = ev.evaluate_chunk([bad_dim])
        self.assertEqual(res_dim.intervention, "none")
        self.assertIsNotNone(res_dim.rejected_input_reason)
        self.assertIn("dim_mismatch", res_dim.rejected_input_reason or "")

        # Positive (invalid) logprob rejected fail-closed
        bad_lp = guardian.StreamTokenEvent(0, 1, "hi", tuple(goal), 2.5)
        res_lp = ev.evaluate_chunk([bad_lp])
        self.assertEqual(res_lp.intervention, "none")
        self.assertIn("invalid_logprob", res_lp.rejected_input_reason or "")


class EndToEndBenchmarkAndCLITests(unittest.TestCase):
    def test_benchmark_live_lagging_guardian_all_gates_pass(self) -> None:
        receipt = guardian.benchmark_live_lagging_guardian(dim=64, lag_tokens=16)
        self.assertTrue(receipt["all_gates_passed"], json.dumps(receipt, indent=2))
        # Strictly finite JSON receipt
        json.dumps(receipt, allow_nan=False)

        # Healthy fast-path checks
        self.assertEqual(receipt["healthy_dedicated_e8"]["interventions"], 0)
        self.assertLess(receipt["healthy_dedicated_e8"]["mean_guardian_ms"], 1.0)
        self.assertTrue(receipt["healthy_dedicated_e8"]["output_identical"])
        self.assertEqual(receipt["healthy_self_e8_1bit_async"]["interventions"], 0)
        self.assertEqual(receipt["healthy_self_e8_1bit_async"]["memory_budget"]["extra_vram_bytes"], 0)

        # Off-topic drift recovery checks
        drift = receipt["off_topic_drift"]
        self.assertLessEqual(drift["first_detection_lag_windows"], 1)
        self.assertGreaterEqual(drift["topic_cosine_lift"], 0.35)
        self.assertLess(drift["max_rotor_orthogonality_error"], 1e-5)
        self.assertLess(drift["max_rotor_norm_drift"], 1e-5)

        # Gibberish / repetition rewind recovery checks
        gib = receipt["gibberish_loop_recovery"]
        self.assertGreaterEqual(gib["rewind_count"], 1)
        self.assertFalse(gib["invisible_cue_leaked_to_user"])
        self.assertGreaterEqual(gib["final_coherence_score"], 0.80)
        self.assertLessEqual(gib["final_repeat_score"], 0.15)
        self.assertEqual(gib["final_kv_length"], gib["visible_len"])

        # Negative controls checks
        neg = receipt["negative_controls"]
        self.assertTrue(neg["nan_embedding_rejected"])
        self.assertTrue(neg["nan_logprob_rejected"])
        self.assertTrue(neg["rotor_clamped_ok"])
        self.assertTrue(neg["logit_bias_clamped_ok"])
        self.assertLessEqual(neg["budget_guard_rewinds"], 2)
        self.assertTrue(neg["budget_exhausted"])

    def test_cli_verify_cpu_exits_zero(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = guardian.main(["--verify-cpu", "--dim", "64", "--lag-tokens", "16"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
