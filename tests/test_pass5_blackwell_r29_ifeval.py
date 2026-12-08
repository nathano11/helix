"""Pass 5 Verification Suite:
  1. Blackwell4MHadamardCache (2-FWHT Hadamard-Domain Attention + K4/V2 + 1-Bit XNOR-POPCNT + YaRN-4x)
  2. Round 29 Read-Only Bridge (Kleinjung Non-Monic GNFS, Fast-ECPP, SIQS Advisor, Yui-Zagier Weber)
  3. Complete 24-Constraint IFEval Strict Verifier + Exact Fraction Math Grader + Dual-Track Scoreboard
  4. 5-Domain EXPERT_SPECS (`long_context_yarn`) + Exact Post-AdamW Nullspace Retraction Invariant
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.advanced_matrix_barriers import OrthogonalNullspaceProjector
from qwen_learning.blackwell_kv_kernel import (
    Blackwell4MConfig,
    Blackwell4MHadamardCache,
    fwht_torch,
    pack_k_int4_groups,
    pack_v_int2_groups,
    unpack_k_int4_groups,
    unpack_v_int2_groups,
)
from qwen_learning.omni_harness import OmniHarnessOrchestrator
from qwen_learning.qwen_benchmarks import (
    grade_ifeval,
    grade_math_boxed,
    render_dual_track_comparison_markdown,
)
from qwen_learning.sieve_surgeon_bridge import (
    prove_prime_fast_ecpp,
    select_kleinjung_nonmonic_gnfs,
    select_siqs_params_surgeon,
    surgeon_status,
    synthesize_weber_poly_r29,
)
from qwen_learning.ultimate_adapters import (
    EXPERT_SPECS,
    TARGET_PRESETS,
    DoRArsLoRALinear,
    train_dora_sft,
)


def test_blackwell_4m_hadamard_xnor_kernel_and_needle_recall() -> None:
    torch.manual_seed(7)
    x = torch.randn(16, 256)
    y = torch.randn(16, 256)
    assert float((fwht_torch(fwht_torch(x)) - x).abs().max().item()) < 1e-5
    assert float(((fwht_torch(x) * fwht_torch(y)).sum(-1) - (x * y).sum(-1)).abs().max().item()) < 1e-4

    # Pack/unpack roundtrip cosine checks
    kp, ks = pack_k_int4_groups(fwht_torch(x), 32)
    ku = unpack_k_int4_groups(kp, ks, 32)
    assert float(F.cosine_similarity(ku, fwht_torch(x), dim=-1).mean().item()) > 0.99

    vp, vs = pack_v_int2_groups(fwht_torch(x), 32)
    vu = unpack_v_int2_groups(vp, vs, 32)
    assert float(F.cosine_similarity(vu, fwht_torch(x), dim=-1).mean().item()) > 0.92

    # 8:1 GQA cache near 4,000,000 YaRN position with 12x RoPE spikes & distant needle!
    cfg = Blackwell4MConfig(
        num_q_heads=16, num_kv_heads=2, head_dim=256,
        n_sinks=4, local_window=32, top_b_distant=64, use_yarn_rope=True,
    )
    cache = Blackwell4MHadamardCache(cfg, device="cpu")
    n_tok = 512
    base_pos = 3_999_488
    k = torch.randn(2, n_tok, 256)
    v = torch.randn(2, n_tok, 256)
    k[:, :, :8] *= 12.0
    needle = 123
    v[:, needle, :] = torch.randn(2, 256) * 4.0

    q = torch.randn(16, 1, 256) * 0.2
    for qh in range(16):
        q[qh, 0, 64:] = k[qh // 8, needle, 64:] * 1.8

    cache.append(k, v, start_pos=base_pos)
    out_sparse, tel_sparse = cache.attend(q, position=base_pos + n_tok, exact_full_scan=False)
    out_full, tel_full = cache.attend(q, position=base_pos + n_tok, exact_full_scan=True)

    assert tel_sparse["xnor_prefilter_used"] is True
    assert tel_sparse["fwhts_per_head_actual"] == 2
    assert tel_full["fwht_compute_reduction_x"] == float(n_tok)
    # Sparse 100-token XNOR decode should closely match full 512-token K4/V2 decode!
    assert float(F.cosine_similarity(out_sparse.squeeze(1), out_full.squeeze(1), dim=-1).mean().item()) > 0.99

    mem = cache.memory_report(full_attn_layers=10)
    assert mem["projected_1m_10layers_gib"] == 5.0
    assert mem["projected_4m_10layers_gib"] == 20.0
    assert mem["compression_vs_fp16_incl_xnor_index"] == 4.0


def test_round29_bridge_and_omni_dispatch(tmp_path: Path) -> None:
    st = surgeon_status()
    assert "round29_non_monic_kleinjung" in st["capabilities"]
    assert "round29_fast_ecpp_bernstein" in st["capabilities"]
    assert "round29_siqs_neural_advisor" in st["capabilities"]
    assert "round29_yui_zagier_weber" in st["capabilities"]

    if st["available"] and st["capabilities"]["round29_yui_zagier_weber"]:
        w71 = synthesize_weber_poly_r29(-71)
        assert w71["ok"] is True
        assert w71["class_number_degree"] == 7
        assert w71["coeffs"] == [-1, 2, 1, -1, -1, -1, 1, 1]

    if st["available"] and st["capabilities"]["round29_non_monic_kleinjung"]:
        # Deterministic 134-bit semiprime (product of two 67-bit primes)
        p67 = (1 << 66) + 5
        q67 = (1 << 66) + 41
        # Ensure Kleinjung runs cleanly and verifies algebraic identity
        kl = select_kleinjung_nonmonic_gnfs(p67 * q67, degree=3, max_nonmonic_cd=200, top_k=6)
        assert kl["ok"] is True
        assert kl["available"] is True

    if st["available"] and st["capabilities"]["round29_fast_ecpp_bernstein"]:
        # Verified 128-bit prime via Round 29 Fast-ECPP + independent certificate check
        p128 = (1 << 127) - 1  # M_127 Mersenne prime!
        fe = prove_prime_fast_ecpp(p128, b_smooth=20_000, time_budget_s=15.0)
        assert fe["verified"] is True
        assert fe["proven"] is True
        assert fe["certificate_steps"] >= 1

        # Verify through OmniHarnessOrchestrator tool dispatch as well!
        orch = OmniHarnessOrchestrator(tmp_path)
        res = orch.dispatch_tool("omni_math_surgeon", {"op": "prove_prime_fecpp", "n": str(p128), "budget_s": 15.0})
        assert res["ok"] is True
        assert res["verified"] is True


def test_ifeval_all_24_constraints_and_fraction_math_grader() -> None:
    # Exact symbolic rational equivalence in grade_math_boxed
    assert grade_math_boxed(r"Therefore the answer is \boxed{\frac{3}{4}}.", "0.75") is True
    assert grade_math_boxed(r"Final: \boxed{\dfrac{6}{8}}", r"\frac{3}{4}") is True
    assert grade_math_boxed(r"Final: \boxed{\frac{1}{3}}", "1/3") is True
    assert grade_math_boxed(r"Final: \boxed{\frac{2}{3}}", "0.75") is False

    # Test representative pass & fail cases across all 24 IFEval instruction families
    cases = [
        ("punctuation:no_comma", {}, "hello world without commas", "hello, world"),
        ("length_constraints:number_words", {"num_words": 4, "relation": "at least"}, "one two three four five", "one two"),
        ("length_constraints:number_sentences", {"num_sentences": 3, "relation": "less than"}, "One. Two.", "One. Two. Three. Four."),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "First para\n***\nSecond para", "Only one para"),
        (
            "length_constraints:nth_paragraph_first_word",
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "weekend"},
            "First para here.\n\nWeekend plans look awesome.",
            "First para here.\n\nMonday plans look busy.",
        ),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*sec one* and **sec two**", "no highlights"),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* alpha\n* beta", "* alpha only"),
        ("detectable_format:title", {}, "<<My Title>>\nBody text.", "No title brackets"),
        ("detectable_format:multiple_sections", {"section_spliter": "PARAGRAPH", "num_sections": 2}, "PARAGRAPH 1 a\nPARAGRAPH 2 b", "PARAGRAPH 1 only"),
        ("detectable_format:json_format", {}, '```json\n{"ok": true}\n```', "not valid json"),
        ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Hi [name] at [address]", "Hi there"),
        ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Body.\nP.S. Don't forget!", "Body without ps."),
        ("change_case:english_lowercase", {}, "all lowercase text!", "Mixed Case Text"),
        ("change_case:english_capital", {}, "ALL CAPS TEXT!", "Mixed Case Text"),
        ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "HELLO WORLD today", "Hello world today"),
        ("keywords:forbidden_words", {"forbidden_words": ["rock"]}, "jazz and classical music", "we love rock music"),
        ("keywords:existence", {"keywords": ["alpha", "beta"]}, "both alpha and beta appear", "only alpha appears"),
        ("keywords:frequency", {"keyword": "story", "frequency": 2, "relation": "at least"}, "a story within a story", "one story only"),
        ("keywords:letter_frequency", {"letter": "#", "let_frequency": 3, "let_relation": "at least"}, "#a #b #c", "#a"),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "Say hi.\nHi there!", "Hi there!"),
        ("combination:two_responses", {}, "First answer\n******\nSecond answer", "Only one answer"),
        ("startend:quotation", {}, '"Wrapped in quotes"', "Not wrapped"),
        ("startend:end_checker", {"end_phrase": "Are we done?"}, "Yes we finished. Are we done?", "Yes we finished."),
        ("language:response_language", {"language": "es"}, "el gato y la casa para los amigos con agua", "the cat and the house for friends"),
    ]
    assert len(cases) == 24
    for iid, kw, good, bad in cases:
        ok_good, _ = grade_ifeval(good, [iid], [kw])
        ok_bad, _ = grade_ifeval(bad, [iid], [kw])
        assert ok_good is True, f"Expected PASS for {iid}"
        assert ok_bad is False, f"Expected FAIL for {iid}"

    # Dual-track scoreboard strictly separates Track 1 vs Track 2
    md = render_dual_track_comparison_markdown(
        {"gsm8k": {"score_pct": 90.0, "passed": 45, "total": 50}},
        {"gsm8k": {"score_pct": 94.0, "passed": 47, "total": 50}},
        {"swe_bench_verified": {"score_pct": 78.0, "passed": 39, "total": 50}},
    )
    assert "Track 1: Local Base (0-tool)" in md
    assert "Track 1: Ultimate (0-tool)" in md
    assert "+4.0 pp" in md
    assert "Track 2: Full Omni Harness" in md

    # Verify CLI run_suite("ifeval") runs cleanly against real state/benchmarks/hf/ifeval.jsonl!
    if Path("state/benchmarks/hf/ifeval.jsonl").is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("qwen_benchmarks_cli", "scripts/qwen_benchmarks.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rep = mod.run_suite("ifeval", lambda _p, _s=None: ("plain response without commas", 0.001), limit=5)
        assert rep["suite"] == "ifeval"
        assert rep["total"] == 5
        assert 0 <= rep["passed"] <= 5


def test_five_domain_specs_and_post_adamw_nullspace_exact_invariance() -> None:
    assert "long_context_yarn" in EXPERT_SPECS
    assert "yarn_long_ctx" in TARGET_PRESETS

    # Tiny causal LM to verify train_dora_sft + use_natural_grad + post-AdamW nullspace retraction!
    torch.manual_seed(11)

    class TinyTok:
        eos_token = ""
        def __call__(self, text: str, add_special_tokens: bool = False, truncation: bool = False, max_length: int = 64):
            ids = [1 + (ord(c) % 30) for c in text[:max_length]]
            return {"input_ids": ids}

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 24)
            self.q_proj = nn.Linear(24, 24, bias=False)
            self.head = nn.Linear(24, 32, bias=False)

        def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, use_cache: bool = False):
            h = self.q_proj(self.emb(input_ids))
            logits = self.head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1), ignore_index=-100)
            return type("Out", (), {"loss": loss, "logits": logits})()

    m = TinyLM()
    dora = DoRArsLoRALinear(m.q_proj, rank=4, alpha=8.0, dropout=0.0)
    m.q_proj = dora

    # Protect a 6-dim orthonormal past-task subspace U_old inside R^{24}
    proj = OrthogonalNullspaceProjector(max_basis_rank=6, energy_threshold=0.999)
    past_acts = torch.randn(32, 6) @ torch.randn(6, 24)
    proj.record_task_activations("q_proj", past_acts)
    u_old = proj.bases["q_proj"]  # (24, k)

    examples = [
        {"prompt": "alpha beta", "completion": "gamma delta"},
        {"prompt": "one two", "completion": "three four"},
    ]
    rep = train_dora_sft(
        m, TinyTok(), {"q_proj": dora}, examples,
        epochs=2, lr=5e-3, grad_accum=1,
        use_natural_grad=True, nullspace_projector=proj,
    )
    assert rep["opt_steps"] >= 2
    # Exact Riemannian projected AdamW invariant: A_t @ U_old == 0 to machine precision!
    leak = float(torch.linalg.vector_norm(dora.lora_A.detach().float() @ u_old.float()).item())
    assert leak < 1e-5, f"Expected exact zero nullspace leak after AdamW + Natural Grad, got {leak}"
