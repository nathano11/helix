"""End-to-End Tests for All 6 Wired Production Systems:
  1. Real Qwen4 DoRA/Nullspace sleep consolidation `train_fn` + `delta_gate` + staged `adapters` + systemd timer.
  2. Real Omni service: verified Unified/Cortical checkpoint behind `/api/omni/chat` (both ServiceApp & Gateway)
     with identical token/rate-limit discipline + systemd unit.
  3. Live planner control injection (bandit / KV surgeon / Woodbury fast-memory / slot_id / n_keep / temp)
     directly into actual outgoing inference requests (not advisory JSON only).
  4. Selectable serving profiles including measured 1.5M/two-slot (`1.5m_2slot_q8`, `1.5m_2slot_q4v`), `2m_2slot_q4v`,
     `4m_1slot_q4`, and `1m_1slot_q8` in `spark_omni_brain.py`, `deploy/serve-1m-vision.sh`, and Docker Compose.
  5. Closed Node A -> Node B scheduled QLoRA/NVFP4 loop with verified bundle, `frozen_eval` exclusion,
     `delta_gate`, and staged `adapters` registry (`deployed=False`).
  6. Automated fast-forward-only repo & Spark artifact sync (strict zero force-push, diverged/dirty refusals,
     SHA-256 artifact manifest & tamper detection, systemd timer).
"""
from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning import adapters, frontier_episodes, split_brain
from qwen_learning.node_b_pipeline import run_node_b_qlora_nvfp4_cycle
from qwen_learning.omni_harness import (
    OmniHarnessOrchestrator,
    OmniTurnRequest,
    apply_planner_controls_to_request,
    create_omni_http_handler,
)
from qwen_learning.repo_sync import (
    build_artifact_manifest,
    inspect_repo_drift,
    sync_artifacts_to_spark,
    sync_git_fast_forward,
    verify_artifact_manifest,
)
from qwen_learning.service import ServiceApp
from qwen_learning.sleep_consolidator import (
    ModelSleepConsolidator,
    build_qwen4_sleep_train_fn,
)
from qwen_learning.spark_omni_brain import (
    LLAMA_SERVE_PROFILES,
    SPARK_OMNI_PROFILES,
    build_spark_1m_serve_command,
    compute_spark_1m_budget,
    resolve_serve_profile,
)
from qwen_learning.unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MiniTokenizer:
    """Fast deterministic char/word-hashed tokenizer for real PyTorch DoRA training tests."""

    pad_token_id = 0
    eos_token_id = 1
    eos_token = ""
    pad_token = ""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [2 + (ord(c) % 60) for c in (text or "x")]
        return ids or [2]

    def __call__(self, text: str, truncation: bool = True, max_length: int = 128, return_tensors: str | None = None, add_special_tokens: bool = True, **_kw):
        ids = self.encode(text, add_special_tokens=add_special_tokens)[:max_length]
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "ok"


class _MiniQwenCausalLM(nn.Module):
    """Tiny causal LM with Qwen-named projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`)."""

    def __init__(self, vocab: int = 64, d_model: int = 32) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model})()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        **_kw,
    ):
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        h = F.silu(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        h = x + self.o_proj(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(logits=logits, loss=loss, hidden_states=h)


def _fake_gguf_exporter(adapter_dir: Path, _base_model: str | Path, out_gguf: Path) -> dict:
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    # Valid GGUF magic + >= 1024 bytes minimum required by adapters.register_artifact
    out_gguf.write_bytes(b"GGUF" + b"\x03\x00\x00\x00" + b"\x00" * 2048)
    return {"exported": True, "gguf_lora_path": str(out_gguf), "bytes": out_gguf.stat().st_size}


def test_1_real_sleep_consolidation_train_fn_gate_and_timer(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(1234)
    ep_file = tmp_path / "split-brain" / "episodes" / "surgeon_rlvr.jsonl"
    ep_file.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"split": "train", "verified": True, "prompt": f"Factor semiprime case {i}", "completion": "Verified answer:\n#### 42"}
        for i in range(6)
    ]
    rows.append({"split": "frozen_eval", "verified": True, "prompt": "NEVER TRAIN ON THIS", "completion": "secret"})
    ep_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    mdl = _MiniQwenCausalLM(vocab=64, d_model=32)
    tok = _MiniTokenizer()
    train_fn = build_qwen4_sleep_train_fn(
        model=mdl,
        tokenizer=tok,
        preset="language_fast",
        rank=4,
        alpha=8.0,
        sft_epochs=6,
        lr=5e-3,
        enable_grpo=False,
        max_length=192,
    )

    # Patch GGUF export so we also verify real staged adapter registration end-to-end!
    import qwen_learning.sleep_consolidator as sc_mod

    monkeypatch.setattr(sc_mod, "export_gguf_lora_if_available", _fake_gguf_exporter)

    cons = ModelSleepConsolidator(tmp_path)
    rep = cons.run_sleep_cycle(train_fn=train_fn, base_model_dir=str(tmp_path), max_items=32)
    assert rep["harvested_count"] == 6
    assert rep["val_loss_after"] < rep["val_loss_before"]
    assert rep["promoted"] is True
    assert rep["delta_gate"]["accepted"] is True
    assert Path(rep["adapter_path"], "adapter_config.json").is_file()
    assert rep["registered_adapter"]["deployed"] is False
    assert rep["registered_adapter"]["status"] == adapters.PROMOTED_STATUS
    # Confirm staged registry actually holds the registered artifact with deployed=False!
    reg_st = adapters.status(tmp_path)
    assert len(reg_st["artifacts"]) == 1
    assert reg_st["activation"]["active_artifact"] is None

    # Verify systemd timer + service units exist and are strictly LF
    for rel in ("deploy/helix-sleep.service", "deploy/helix-sleep.timer"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")


def test_2_and_3_omni_service_verified_checkpoint_token_discipline_and_planner_injection(tmp_path: Path) -> None:
    torch.manual_seed(77)
    # 1. Save a real verified UnifiedOmniBrainModel checkpoint (with 4M context!) under state_dir
    ckpt_dir = tmp_path / "release" / "helix-unified-omni-1.5b"

    class _TinyBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": 64})()
            self.embed_tokens = nn.Embedding(64, 64)
            self.proj = nn.Linear(64, 64)
            self.lm_head = nn.Linear(64, 64, bias=False)

        def forward(self, *, inputs_embeds, attention_mask=None, labels=None):
            h = F.silu(self.proj(inputs_embeds))
            return {"hidden_states": h, "logits": self.lm_head(h), "loss": None}

    omni = UnifiedOmniBrainModel(
        _TinyBB(),
        UnifiedOmniConfig(
            backbone_name_or_path="tiny-verified",
            d_model=64,
            image_size=32,
            patch_size=16,
            audio_n_mels=80,
            audio_out_frames=16,
            spatial_num_points=16,
            contrastive_dim=32,
            zimage_cond_dim=128,
            meta_queries=4,
            max_context_tokens=4_194_304,
        ),
    )
    omni.save_unified_checkpoint(ckpt_dir, include_full_backbone=False, export_nvfp4_cortical=False)

    # Seed a Woodbury fast-memory fact to prove live injection into outgoing inference messages!
    orch_seed = OmniHarnessOrchestrator(tmp_path)
    orch_seed.fast_memory.remember("gnfs_rule", "Use Kleinjung degree-3 non-monic with delta shift on 233-bit N")

    # 2. Capturing upstream client double verifies ACTUAL outgoing inference payload!
    captured_calls: list[dict] = []

    class _CapturingClient:
        model = "qwen4-35b-a3b"
        base_url = "http://127.0.0.1:8091"

        def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=512,
                 adapter=None, cache_prompt=False, extra=None, temperature=0, cancel=None):
            captured_calls.append({
                "messages": messages,
                "tools": tools,
                "max_tokens": max_tokens,
                "cache_prompt": cache_prompt,
                "extra": extra,
                "temperature": temperature,
            })
            return {
                "choices": [{"message": {"role": "assistant", "content": "Factored with Kleinjung GNFS."}}],
                "usage": {"completion_tokens": 12},
            }

    workflow = SimpleNamespace(state_dir=str(tmp_path), client=_CapturingClient())
    app = ServiceApp(workflow, token="service-secret-token")

    auth_hdrs = {
        "Host": "127.0.0.1:8092",
        "X-Qwen-Token": "service-secret-token",
        "Content-Type": "application/json",
    }
    # Token discipline: missing token -> 403 (exact same auth gate as /api/chat in ServiceApp)
    code_unauth, _hdrs, _body = app.handle("POST", "/api/omni/chat", {"Host": "127.0.0.1:8092"}, json.dumps({"prompt": "hi"}).encode())
    assert code_unauth == 403

    # Valid token on GET /api/omni/status reports verified checkpoint
    code_st, _h, body_st = app.handle("GET", "/api/omni/status", auth_hdrs)
    assert code_st == 200
    st_json = json.loads(body_st)
    assert st_json["omni_checkpoint"]["available"] is True

    # Valid token on POST /api/omni/chat runs verified checkpoint + injects planner controls into client.chat!
    req_body = json.dumps({
        "prompt": "Apply gnfs_rule to factor a 233-bit semiprime with GNFS",
        "spark_profile": "spark_1.5m_2slot_q4v",
        "context_tokens_used": 2_000_000,
    }).encode()
    code_ok, _h, body_ok = app.handle("POST", "/api/omni/chat", auth_hdrs, req_body)
    assert code_ok == 200
    resp = json.loads(body_ok)
    assert resp["ok"] is True
    assert resp["omni_checkpoint"]["verified"] is True
    assert resp["omni_checkpoint"]["max_context_tokens"] == 4_194_304
    assert resp["omni_checkpoint"]["checkpoint_sha256"]
    assert resp["controls_applied"]["bandit_domain"] == "frontier_math"
    assert resp["controls_applied"]["temperature"] == 0.15
    assert resp["controls_applied"]["id_slot"] == 1  # 2-slot profile routes math to slot 1!
    assert resp["controls_applied"]["fast_memory_injected"] >= 1

    # Prove the ACTUAL outgoing call to client.chat received the injected controls!
    assert len(captured_calls) == 1
    sent = captured_calls[0]
    assert sent["temperature"] == 0.15
    assert sent["cache_prompt"] is True
    assert sent["extra"]["id_slot"] == 1
    assert sent["extra"]["min_p"] == 0.05
    assert sent["extra"]["n_keep"] >= 64
    sys_msg = sent["messages"][0]["content"]
    user_msg = sent["messages"][-1]["content"]
    # Prefix invariance: system prompt is NEVER mutated per-turn; planner note lives at the suffix!
    assert "[HELIX-PLANNER]" not in sys_msg
    assert "[HELIX-PLANNER]" in user_msg and "Kleinjung degree-3" in user_msg

    # Plain POST /api/chat keeps Omni planner OFF by default (zero temp drift, zero prefix mutation)
    chat_body = json.dumps({"messages": [{"role": "user", "content": "Factor RSA semiprime with gnfs_rule"}]}).encode()
    code_c, _h, body_c = app.handle("POST", "/api/chat", auth_hdrs, chat_body)
    assert code_c == 200
    chat_resp_off = json.loads(body_c)
    assert "controls_applied" not in chat_resp_off
    assert len(captured_calls) == 2
    assert captured_calls[1]["temperature"] == 0

    # When operator opts in via HELIX_OMNI_PLANNER=on, plain /api/chat injects suffix planner controls WITHOUT drifting temperature!
    import os
    old_planner = os.environ.get("HELIX_OMNI_PLANNER")
    os.environ["HELIX_OMNI_PLANNER"] = "on"
    try:
        code_c2, _h2, body_c2 = app.handle("POST", "/api/chat", auth_hdrs, chat_body)
        assert code_c2 == 200
        chat_resp = json.loads(body_c2)
        assert chat_resp["controls_applied"]["bandit_domain"] == "frontier_math"
        assert len(captured_calls) == 3
        assert captured_calls[2]["extra"]["min_p"] == 0.05
        assert captured_calls[2]["temperature"] == 0
        assert "[HELIX-PLANNER]" in captured_calls[2]["messages"][-1]["content"]
    finally:
        if old_planner is None:
            os.environ.pop("HELIX_OMNI_PLANNER", None)
        else:
            os.environ["HELIX_OMNI_PLANNER"] = old_planner

    # Explicit user temperature overrides planner default cleanly
    plan_sample = orch_seed.plan_turn(OmniTurnRequest(prompt="Factor semiprime"))
    ctrl_override, ctrl_meta = apply_planner_controls_to_request(plan_sample, {"messages": []}, user_temperature=0.85)
    assert ctrl_override["temperature"] == 0.85 and ctrl_meta["temperature"] == 0.85

    # 3. Standalone Omni Gateway HTTP token discipline + llama-native HTTP 400 fallback
    strict_calls: list[dict] = []

    class _StrictOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            b = json.loads(self.rfile.read(ln).decode("utf-8"))
            strict_calls.append(b)
            if "n_keep" in b or "cache_prompt" in b:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"unknown llama fields"}')
                return
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "Strict retry OK"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _StrictOpenAIHandler)
    up_port = upstream.server_address[1]
    gw = ThreadingHTTPServer(("127.0.0.1", 0), create_omni_http_handler(tmp_path, token="gw-secret-tok"))
    gw_port = gw.server_address[1]
    t1 = threading.Thread(target=upstream.serve_forever, daemon=True)
    t2 = threading.Thread(target=gw.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        # /health is open for systemd probes
        with urlopen(f"http://127.0.0.1:{gw_port}/health", timeout=5) as r:
            assert json.loads(r.read())["ok"] is True
        # /api/omni/status requires token when HELIX_OMNI_TOKEN is set
        with pytest.raises(HTTPError) as exc_i:
            urlopen(f"http://127.0.0.1:{gw_port}/api/omni/status", timeout=5)
        assert exc_i.value.code == 401
        exc_i.value.close()
        # /api/omni/chat with valid token sends planner controls & retries cleanly on strict 400!
        req = Request(
            f"http://127.0.0.1:{gw_port}/api/omni/chat",
            data=json.dumps({
                "prompt": "Factor a 190-bit semiprime",
                "base_url": f"http://127.0.0.1:{up_port}",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer gw-secret-tok"},
            method="POST",
        )
        with urlopen(req, timeout=10) as r:
            gw_resp = json.loads(r.read())
        assert gw_resp["ok"] is True and gw_resp["content"] == "Strict retry OK"
        assert gw_resp["omni_checkpoint"]["verified"] is True
        assert len(strict_calls) == 2
        assert "n_keep" in strict_calls[0] and "n_keep" not in strict_calls[1]
    finally:
        gw.shutdown()
        gw.server_close()
        upstream.shutdown()
        upstream.server_close()

    # Verify systemd gateway unit exists and is LF-only
    gw_unit = REPO_ROOT / "deploy" / "helix-omni-gateway.service"
    assert gw_unit.is_file() and b"\r" not in gw_unit.read_bytes()
    assert "qwen_learning.omni_harness" in gw_unit.read_text(encoding="utf-8")


def test_4_selectable_serving_profiles_1_5m_two_slot_and_q4v() -> None:
    for pname in ("spark_1.5m_2slot_q8", "spark_1.5m_2slot_q4v"):
        assert pname in SPARK_OMNI_PROFILES
        b = compute_spark_1m_budget(pname, spark_ram_gb=128.0)
        assert b["fits_spark_128gb"] is True
        assert b["free_headroom_gb"] > 55.0
        cmd = build_spark_1m_serve_command(pname)
        assert "--ctx-size" in cmd and "1572864" in cmd
        assert "--parallel" in cmd and "2" in cmd

    # Verify q4-V uses less KV RAM than q8-V
    b_q8 = compute_spark_1m_budget("spark_1.5m_2slot_q8")
    b_q4 = compute_spark_1m_budget("spark_1.5m_2slot_q4v")
    assert b_q4["context_1m"]["total_context_memory_gb"] < b_q8["context_1m"]["total_context_memory_gb"]

    for name in ("1m_1slot_q8", "1.5m_2slot_q8", "1.5m_2slot_q4v", "2m_2slot_q4v", "4m_1slot_q4"):
        p = resolve_serve_profile(name)
        assert p["name"] == name and p["ctx_per_slot"] >= 786_432
    assert resolve_serve_profile("1.5m_2slot_q4v")["parallel"] == 2
    assert resolve_serve_profile("1.5m_2slot_q4v")["ctv"] == "q4_0"

    # Verify deploy/serve-1m-vision.sh and docker-compose expose all selectable profiles
    serve_txt = (REPO_ROOT / "deploy" / "serve-1m-vision.sh").read_text(encoding="utf-8")
    for name in LLAMA_SERVE_PROFILES:
        assert name in serve_txt
    assert "LLAMA_SERVE_PROFILE" in serve_txt and "serve-profile.txt" in serve_txt
    compose_txt = (REPO_ROOT / "docker" / "docker-compose.helix-ultimate.yml").read_text(encoding="utf-8")
    assert "QWEN4_SERVE_PROFILE" in compose_txt and "1.5m_2slot_q4v" in compose_txt


def test_5_closed_node_a_to_node_b_qlora_nvfp4_gated_loop(tmp_path: Path) -> None:
    torch.manual_seed(99)
    # Build verified Node A episodes covering train, val, and frozen_eval splits using canonical split_for
    primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197]
    records = []
    splits_seen = set()
    for i in range(len(primes)):
        for j in range(i + 1, len(primes)):
            p, q = primes[i], primes[j]
            n = p * q
            prob = {"kind": "semiprime", "n": str(n), "bits": n.bit_length()}
            sp = frontier_episodes.split_for(prob)
            rec = {
                "schema": frontier_episodes.SCHEMA,
                "created_at": 1700000000 + len(records),
                "split": sp,
                "problem": prob,
                "engine": "helix:siqs",
                "action": {"fb_size": 1200},
                "telemetry": {"elapsed_s": 0.05},
                "certificate": {"factors": [str(p), str(q)], "verified": True, "method": "exact_product"},
                "reward": 1.0,
                "verification_reason": "exact product",
            }
            ok, reason = frontier_episodes.validate_episode(rec)
            assert ok, reason
            records.append(rec)
            splits_seen.add(sp)
            if len(records) >= 24 and {"train", "val", "frozen_eval"}.issubset(splits_seen):
                break
        if len(records) >= 24 and {"train", "val", "frozen_eval"}.issubset(splits_seen):
            break
    assert {"train", "val", "frozen_eval"}.issubset(splits_seen)

    ep_jsonl = tmp_path / "node_a_episodes.jsonl"
    frontier_episodes.write_jsonl(ep_jsonl, records)
    bundle_tgz = tmp_path / "node_a_bundle.tar.gz"
    split_brain.build_bundle(ep_jsonl, bundle_tgz)

    mdl = _MiniQwenCausalLM(vocab=64, d_model=32)
    tok = _MiniTokenizer()
    state_dir = tmp_path / "node_b_state"
    rep = run_node_b_qlora_nvfp4_cycle(
        bundle_tgz,
        state_dir=state_dir,
        model=mdl,
        tokenizer=tok,
        params_b=1.5,
        weight_dtype="nf4",
        available_gib=24.0,
        rank=4,
        alpha=8.0,
        epochs=6,
        lr=5e-3,
        min_improvement=0.001,
        max_length=192,
        gguf_export_fn=_fake_gguf_exporter,
    )
    assert rep["frozen_eval_touched"] is False
    assert rep["val_loss_after"] < rep["val_loss_before"]
    assert rep["nvfp4_delta"]["mean_cosine"] > 0.90
    assert rep["delta_gate"]["accepted"] is True
    assert rep["adapter_lifecycle"]["registered"] is True
    assert rep["adapter_lifecycle"]["deployed"] is False
    assert rep["adapter_lifecycle"]["status"] == adapters.PROMOTED_STATUS
    # Confirm live activation did NOT happen silently!
    assert adapters.status(state_dir)["activation"]["active_artifact"] is None

    for rel in ("deploy/helix-node-b-train.service", "deploy/helix-node-b-train.timer"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")


def test_6_automated_fast_forward_repo_and_spark_artifact_sync(tmp_path: Path) -> None:
    def _git(cwd: Path, *args: str) -> None:
        r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"git {args} failed: {r.stderr}"

    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")

    dev = tmp_path / "dev"
    _git(tmp_path, "clone", str(bare), str(dev))
    _git(dev, "config", "user.email", "test@helix.local")
    _git(dev, "config", "user.name", "HELIX Test")
    (dev / "README.md").write_text("v1\n", encoding="utf-8")
    _git(dev, "add", "README.md")
    _git(dev, "commit", "-m", "initial")
    _git(dev, "push", "-u", "origin", "main")

    spark = tmp_path / "spark"
    _git(tmp_path, "clone", str(bare), str(spark))
    _git(spark, "config", "user.email", "spark@helix.local")
    _git(spark, "config", "user.name", "Spark Test")

    # 1. Commit on dev -> ahead=1, fast_forward_push_safe=True
    (dev / "README.md").write_text("v2\n", encoding="utf-8")
    _git(dev, "add", "README.md")
    _git(dev, "commit", "-m", "v2")
    drift = inspect_repo_drift(dev)
    assert drift["ahead"] == 1 and drift["behind"] == 0 and drift["fast_forward_push_safe"] is True

    # 2. Fast-forward push from dev -> origin, then fast-forward pull on spark
    push_rep = sync_git_fast_forward(dev, mode="push", dry_run=False)
    assert push_rep["ok"] is True and push_rep["action"] == "push_ff_only"
    pull_rep = sync_git_fast_forward(spark, mode="pull", dry_run=False)
    assert pull_rep["ok"] is True and pull_rep["action"] == "pull_ff_only"
    assert (spark / "README.md").read_text(encoding="utf-8") == "v2\n"

    # 3. Dirty tracked file refuses pull
    (dev / "README.md").write_text("v3\n", encoding="utf-8")
    _git(dev, "add", "README.md")
    _git(dev, "commit", "-m", "v3")
    assert sync_git_fast_forward(dev, mode="push", dry_run=False)["ok"] is True
    (spark / "README.md").write_text("dirty-local\n", encoding="utf-8")
    dirty_rep = sync_git_fast_forward(spark, mode="pull", dry_run=False)
    assert dirty_rep["ok"] is False and dirty_rep["action"] == "refused_dirty_worktree"

    # 4. Diverged branch strictly refused (NEVER force-pushes!)
    _git(spark, "add", "README.md")
    _git(spark, "commit", "-m", "diverged-spark")
    div_rep = sync_git_fast_forward(spark, mode="push", dry_run=False)
    assert div_rep["ok"] is False and div_rep["action"] == "refused_diverged"

    # 5. SHA-256 artifact manifest, tamper detection, and dry-run Spark sync receipt
    art_file = dev / "state" / "adapters" / "registry.json"
    art_file.parent.mkdir(parents=True, exist_ok=True)
    art_file.write_text('{"version": 1, "artifacts": []}\n', encoding="utf-8")
    mf = build_artifact_manifest(dev, rel_paths=["state/adapters/registry.json"])
    assert mf["artifact_count"] == 1 and verify_artifact_manifest(dev, mf)["verified"] is True
    sync_rep = sync_artifacts_to_spark(dev, spark_host="nollspark@spark", dry_run=True, rel_paths=["state/adapters/registry.json"])
    assert sync_rep["ok"] is True and sync_rep["checksum_verified"] is True and len(sync_rep["planned_commands"]) == 1
    # Tamper detection catches modified artifact!
    art_file.write_text('{"tampered": true}\n', encoding="utf-8")
    assert verify_artifact_manifest(dev, mf)["verified"] is False

    for rel in ("deploy/helix-sync.service", "deploy/helix-sync.timer"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")
