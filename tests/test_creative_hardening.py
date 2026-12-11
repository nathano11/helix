"""Comprehensive Verification Tests for All 7 Creative Hardening Solutions:
  1. Sleep & Node B maintenance gate (foreground lease + pause autonomy/llama + MemAvailable + --stage-adapter + restore).
  2. Portable unified checkpoint (model name/revision + tokenizer metadata, zero Windows paths) + Spark conversion/load test.
  3. Dedicated Omni inference service (unified checkpoint loading, /api/omni/chat JSON & SSE with token discipline,
     loopback gateway proxy & feature-flagged UI/gateway routing via `omni_chat` / `omni_gateway_url`).
  4. Planner output fed into live inference (bandit, surgeons, KV cache, MoE router, fast memory, id_slot=1 interactive
     isolation on 2-slot servers, custom PyTorch `generate_omni` decode path, and `/api/chat-stream` stats).
  5. Live 4M serving profile benchmark gate before enabling (`verify_profile_adoption_receipt`, `spark_benchmark_profiles.py`).
  6. Automated repo/artifact sync + Node B learner refresh (`sync_repo_to_spark_via_bundle`, `sync_node_a_to_b_full`,
     `restart_node_b_units_if_changed`, `deploy/helix-sync.service`, `deploy/helix-sudoers`).
  7. Accurate 1-slot/2-slot operational comment & safe `1m_1slot_q8` default (adopt 2-slot only after fresh measurement).
"""
from __future__ import annotations

import json
import subprocess
import sys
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

from qwen_learning import foreground, settings
from qwen_learning.omni_harness import (
    OmniHarnessOrchestrator,
    OmniTurnRequest,
    apply_planner_controls_to_request,
    create_omni_http_handler,
)
from qwen_learning.repo_sync import (
    restart_node_b_units_if_changed,
    sync_node_a_to_b_full,
    sync_repo_to_spark_via_bundle,
)
from qwen_learning.service import ServiceApp
from qwen_learning.sleep_consolidator import SleepMaintenanceGate
from qwen_learning.spark_omni_brain import (
    LLAMA_SERVE_PROFILES,
    resolve_serve_profile,
    verify_profile_adoption_receipt,
)
from qwen_learning.unified_omni_model import (
    UnifiedOmniBrainModel,
    UnifiedOmniConfig,
    canonicalize_backbone_reference,
    is_host_specific_path,
    migrate_unified_checkpoint_to_portable,
    resolve_portable_backbone_source,
    unpack_nvfp4_cortical_state_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from spark_benchmark_profiles import build_llama_profile_command  # noqa: E402
from verify_spark_omni_checkpoint import verify_portable_unified_checkpoint  # noqa: E402


class _TinyPortableBackbone(nn.Module):
    def __init__(self, d_model: int = 64, vocab: int = 64) -> None:
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {
                "hidden_size": d_model,
                "to_dict": lambda self: {"_name_or_path": r"C:\Users\natha\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306"},
                "save_pretrained": lambda self, out: (Path(out) / "config.json").write_text(
                    json.dumps({"_name_or_path": r"C:\Users\natha\models\local-copy", "hidden_size": d_model}),
                    encoding="utf-8",
                ),
            },
        )()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.last_generate_kwargs: dict = {}

    def forward(self, *, inputs_embeds, attention_mask=None, labels=None):
        h = F.silu(self.proj(inputs_embeds))
        return {"hidden_states": h, "logits": self.lm_head(h), "loss": None}

    def generate(self, **kwargs):
        self.last_generate_kwargs = dict(kwargs)
        return torch.tensor([[5, 6, 7]], dtype=torch.long)


class _TinyPortableTokenizer:
    vocab_size = 64
    model_max_length = 131072
    bos_token = None
    eos_token = "<|im_end|>"
    pad_token = "<|endoftext|>"
    bos_token_id = None
    eos_token_id = 1
    pad_token_id = 0
    chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        return SimpleNamespace(input_ids=torch.tensor([[2, 3, 4]], dtype=torch.long))

    def decode(self, ids, skip_special_tokens=True):
        return "decoded-omni-reply"

    def save_pretrained(self, out_dir: str) -> None:
        (Path(out_dir) / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "Qwen2Tokenizer", "model_max_length": 131072, "eos_token": "<|im_end|>"}),
            encoding="utf-8",
        )


def test_1_sleep_and_node_b_maintenance_gate_contract_and_restore(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    active_units = {"helix-autonomy.service", "llama.service"}

    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        action, unit = cmd[3], cmd[4]
        if action == "is-active":
            return subprocess.CompletedProcess(cmd, 0 if unit in active_units else 3, stdout="active\n" if unit in active_units else "inactive\n", stderr="")
        if action == "stop":
            active_units.discard(unit)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if action == "start":
            active_units.add(unit)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unknown")

    gate = SleepMaintenanceGate(
        tmp_path,
        source="helix-sleep-maintenance",
        min_avail_gib=90.0,
        manage_systemd=True,
        cmd_runner=fake_runner,
        mem_avail_fn=lambda: 98.5,
        llama_live_fn=lambda _url: "llama.service" in active_units,
    )
    # Even when training raises, BOTH services must restore (llama first) and foreground lease must release!
    with pytest.raises(RuntimeError, match="simulated-train-boom"):
        with gate:
            lease = foreground.active(tmp_path)
            assert lease is not None and lease["source"] == "helix-sleep-maintenance"
            assert "llama.service" not in active_units and "helix-autonomy.service" not in active_units
            raise RuntimeError("simulated-train-boom")

    assert foreground.active(tmp_path) is None
    rec = gate.receipt()
    assert rec["lease_acquired"] is True and rec["lease_released"] is True
    assert rec["stopped_units"] == ["helix-autonomy.service", "llama.service"]
    assert rec["restored_units"] == ["llama.service", "helix-autonomy.service"]
    assert active_units == {"helix-autonomy.service", "llama.service"}

    # Low MemAvailable must abort BEFORE training runs and still restore services + release lease
    gate_low = SleepMaintenanceGate(
        tmp_path,
        min_avail_gib=95.0,
        manage_systemd=True,
        wait_mem_seconds=0.0,
        cmd_runner=fake_runner,
        mem_avail_fn=lambda: 16.0,
        llama_live_fn=lambda _url: False,
    )
    with pytest.raises(RuntimeError, match="MemAvailable"):
        with gate_low:
            pytest.fail("training must not run when MemAvailable is below gate")
    assert foreground.active(tmp_path) is None
    assert active_units == {"helix-autonomy.service", "llama.service"}

    # Verify systemd units, maintenance wrappers, and spark_deploy.sh opt-in gate (all strictly LF!)
    for rel in (
        "scripts/spark_sleep_maintenance.sh",
        "scripts/spark_node_b_maintenance.sh",
        "deploy/helix-sleep.service",
        "deploy/helix-node-b-train.service",
        "deploy/helix-sudoers",
        "scripts/spark_deploy.sh",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), f"{rel} must be LF-only"

    sleep_unit = (REPO_ROOT / "deploy" / "helix-sleep.service").read_text(encoding="utf-8")
    assert "spark_sleep_maintenance.sh" in sleep_unit
    sleep_sh = (REPO_ROOT / "scripts" / "spark_sleep_maintenance.sh").read_text(encoding="utf-8")
    assert "foreground.activate" in sleep_sh and "--stage-adapter" in sleep_sh
    assert "systemctl stop llama.service" in sleep_sh and "systemctl stop helix-autonomy.service" in sleep_sh
    deploy_sh = (REPO_ROOT / "scripts" / "spark_deploy.sh").read_text(encoding="utf-8")
    assert "--enable-sleep" in deploy_sh and "--enable-node-b-train" in deploy_sh


def _fake_weight_file_bytes() -> bytes:
    """Tiny file with a valid safetensors header (u64-LE length + JSON) so model-dir checks see real weights."""
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [16], "data_offsets": [0, 64]}}).encode("utf-8")
    return len(hdr).to_bytes(8, "little") + hdr + b"\x01" * 64


def test_2_portable_unified_checkpoint_and_spark_conversion_load(tmp_path: Path) -> None:
    torch.manual_seed(7)
    win_cache = r"C:\Users\natha\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert is_host_specific_path(win_cache) is True
    name, rev = canonicalize_backbone_reference(win_cache)
    assert name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert rev == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

    ckpt_dir = tmp_path / "portable-omni"
    bb = _TinyPortableBackbone(d_model=64)
    tok = _TinyPortableTokenizer()
    omni = UnifiedOmniBrainModel(
        bb,
        UnifiedOmniConfig(
            backbone_name_or_path=win_cache,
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
    save_rep = omni.save_unified_checkpoint(
        ckpt_dir,
        tokenizer=tok,
        include_full_backbone=True,
        export_nvfp4_cortical=True,
    )
    assert save_rep["portable_checkpoint"] is True
    assert save_rep["backbone_model_name"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert save_rep["backbone_revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

    # Zero Windows/host paths persisted in either unified_omni_config.json or config.json!
    ucfg = json.loads((ckpt_dir / "unified_omni_config.json").read_text(encoding="utf-8"))
    assert not is_host_specific_path(ucfg["backbone_name_or_path"])
    assert ucfg["backbone_model_name"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert ucfg["backbone_revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert ucfg["tokenizer_metadata"]["portable"] is True
    assert ucfg["tokenizer_metadata"]["eos_token"] == "<|im_end|>"
    hcfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    assert not is_host_specific_path(hcfg.get("_name_or_path"))

    # Run the real Spark-side conversion/load verification script logic end-to-end!
    ver = verify_portable_unified_checkpoint(ckpt_dir, device="cpu", check_full_backbone=True, min_nvfp4_cosine=0.98)
    assert ver["ok"] is True, ver
    assert ver["nvfp4_conversion_check"]["passes_threshold"] is True
    assert ver["forward_4m_check"]["outputs_finite"] is True
    assert ver["runtime_infer_check"]["verified"] is True

    # Test portable backbone resolution against a simulated Spark ~/models dir
    spark_models = tmp_path / "spark_models"
    (spark_models / "Qwen2.5-1.5B-Instruct").mkdir(parents=True)
    # A models dir only counts when it holds real weights (a bare/config-only dir is skipped).
    (spark_models / "Qwen2.5-1.5B-Instruct" / "model.safetensors").write_bytes(_fake_weight_file_bytes())
    res = resolve_portable_backbone_source(ckpt_dir, models_root=spark_models)
    assert res["resolved_kind"] == "local_models_dir"
    assert res["backbone_model_name"] == "Qwen/Qwen2.5-1.5B-Instruct"

    # Test in-place migration of a legacy Windows-path checkpoint
    ucfg["backbone_name_or_path"] = win_cache
    ucfg.pop("backbone_model_name", None)
    ucfg.pop("backbone_revision", None)
    ucfg.pop("portable_checkpoint", None)
    (ckpt_dir / "unified_omni_config.json").write_text(json.dumps(ucfg), encoding="utf-8")
    mig = migrate_unified_checkpoint_to_portable(ckpt_dir)
    assert mig["portable_checkpoint"] is True and mig["backbone_model_name"] == "Qwen/Qwen2.5-1.5B-Instruct"

    # Test NVFP4-only cortical load fallback
    (ckpt_dir / "omni_cortical_modules_bf16.safetensors").unlink()
    unpacked = unpack_nvfp4_cortical_state_dict(ckpt_dir / "omni_cortical_modules_nvfp4.safetensors")
    assert len(unpacked) > 0
    reloaded = UnifiedOmniBrainModel.load_unified_checkpoint(ckpt_dir, _TinyPortableBackbone(d_model=64), load_full_weights=False)
    assert reloaded.cfg.backbone_model_name == "Qwen/Qwen2.5-1.5B-Instruct"


def test_3_and_4_dedicated_omni_service_feature_flag_proxy_and_planner_controls(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(11)
    # 1. Seed a portable unified checkpoint & Woodbury fact
    ckpt_dir = tmp_path / "release" / "helix-unified-omni-1.5b"
    bb = _TinyPortableBackbone(d_model=64)
    tok = _TinyPortableTokenizer()
    omni = UnifiedOmniBrainModel(
        bb,
        UnifiedOmniConfig(
            backbone_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
            backbone_revision="rev123",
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
    omni.save_unified_checkpoint(ckpt_dir, tokenizer=tok, include_full_backbone=False, export_nvfp4_cortical=False)
    orch_seed = OmniHarnessOrchestrator(tmp_path)
    orch_seed.fast_memory.remember("poly_hint", "Use degree-3 Kleinjung non-monic polynomial")

    # 2. Verify Item #4: ALL planner controls (bandit, surgeon, KV, MoE, fast-memory, id_slot=1 interactive isolation)
    plan = orch_seed.plan_turn(OmniTurnRequest(prompt="Factor semiprime using poly_hint", spark_profile="spark_1.5m_2slot_q4v", context_tokens_used=760_000))
    plan["surgeon_controls"]["gnfs_poly_surgeon_v2"] = {"ready": True, "prediction": {"log_cd": 3.2, "prefer_d5": 0.0}}
    plan["surgeon_controls"]["kv_cache"] = {"ready": True, "prediction": {"keep_ratio": 0.4, "sink_tokens": 32, "evict_threshold": 0.80}}
    req_2slot, ctrl_2slot = apply_planner_controls_to_request(plan, {"messages": [{"role": "user", "content": "Factor N"}], "max_tokens": 2048})
    assert req_2slot["id_slot"] == 1  # Interactive never collides with background slot 0!
    assert req_2slot["max_tokens"] == 1024  # Clamped because context fill 760k/786k >= 0.80 evict_threshold!
    assert req_2slot["n_keep"] == int(round(32 + 512 * 0.4))
    assert req_2slot["repeat_penalty"] == 1.05
    assert "gnfs_poly_surgeon_v2" in ctrl_2slot["surgeon_recommendations"]
    assert "surgeons=[" in req_2slot["messages"][0]["content"]
    assert "Kleinjung" in req_2slot["messages"][0]["content"]

    # On 1-slot server, id_slot must NOT be emitted
    plan_1slot = orch_seed.plan_turn(OmniTurnRequest(prompt="Explain primes", spark_profile="spark_balanced_1m"))
    req_1slot, ctrl_1slot = apply_planner_controls_to_request(plan_1slot, {"messages": [{"role": "user", "content": "hi"}]})
    assert "id_slot" not in req_1slot and ctrl_1slot["id_slot"] is None

    # Custom PyTorch decode path receives planner controls directly!
    gen_out = omni.generate_omni(tok, "Factor N", max_new_tokens=64, planner_controls=ctrl_2slot)
    assert gen_out["decode_controls_applied"]["do_sample"] is True
    assert gen_out["decode_controls_applied"]["temperature"] == ctrl_2slot["temperature"]
    assert gen_out["decode_controls_applied"]["top_p"] == ctrl_2slot["top_p"]
    assert bb.last_generate_kwargs["temperature"] == ctrl_2slot["temperature"]

    # 3. Dedicated Omni Gateway + upstream mock + ServiceApp feature-flag routing & token discipline!
    upstream_hits: list[dict] = []

    class _MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            b = json.loads(self.rfile.read(ln).decode("utf-8"))
            upstream_hits.append(b)
            raw = json.dumps({"choices": [{"message": {"role": "assistant", "content": "Omni gateway reply OK"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    up_port = up.server_address[1]
    monkeypatch.setenv("HELIX_UPSTREAM_URL", f"http://127.0.0.1:{up_port}")
    monkeypatch.setenv("HELIX_OMNI_TOKEN", "omni-gw-secret")

    gw = ThreadingHTTPServer(("127.0.0.1", 0), create_omni_http_handler(tmp_path, token="omni-gw-secret"))
    gw_port = gw.server_address[1]
    threading.Thread(target=up.serve_forever, daemon=True).start()
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    try:
        # Configure ServiceApp with dedicated Omni gateway URL and toggle feature flag `omni_chat`!
        settings.set("omni_gateway_url", f"http://127.0.0.1:{gw_port}", tmp_path)
        settings.set("omni_chat", False, tmp_path)

        plain_calls: list[dict] = []

        class _DummyClient:
            model = "plain-model"
            base_url = "http://127.0.0.1:8091"

            def chat(self, messages, **_kw):
                plain_calls.append({"messages": messages})
                return {"choices": [{"message": {"role": "assistant", "content": "Plain chat reply"}}]}

        wf = SimpleNamespace(state_dir=str(tmp_path), client=_DummyClient())
        app = ServiceApp(wf, token="svc-tok")
        hdrs = {"Host": "127.0.0.1:8092", "X-Qwen-Token": "svc-tok", "Content-Type": "application/json"}

        # Feature flag OFF: /api/chat uses plain client; /api/omni/status proxies to dedicated gateway!
        code_st, _, body_st = app.handle("GET", "/api/omni/status", hdrs)
        assert code_st == 200
        st = json.loads(body_st)
        assert st["routed_via"] == "dedicated_omni_gateway"
        assert st["omni_chat_enabled"] is False

        code_plain, _, body_plain = app.handle("POST", "/api/chat", hdrs, json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode())
        assert code_plain == 200 and len(plain_calls) == 1

        # Feature flag ON: /api/chat and /api/chat-stream route through dedicated Omni gateway, and UI page exposes omni_chat=true!
        settings.set("omni_chat", True, tmp_path)
        code_page, _, body_page = app.handle("GET", "/", {"Host": "127.0.0.1:8092"})
        assert code_page == 200 and b'"omni_chat": true' in body_page

        code_omni_chat, _, body_omni_chat = app.handle("POST", "/api/chat", hdrs, json.dumps({"messages": [{"role": "user", "content": "Factor semiprime"}]}).encode())
        assert code_omni_chat == 200
        oc = json.loads(body_omni_chat)
        assert oc["routed_via"] == "dedicated_omni_gateway"
        assert oc["content"] == "Omni gateway reply OK"
        assert oc["omni_checkpoint"]["verified"] is True
        assert len(plain_calls) == 1  # Plain client NOT called when omni_chat flag is ON!

        # /api/chat-stream under feature flag ON streams clean SSE frames from dedicated Omni gateway!
        code_sse, ctype_sse, stream_iter = app.handle("POST", "/api/chat-stream", hdrs, json.dumps({"messages": [{"role": "user", "content": "Factor semiprime"}]}).encode())
        assert code_sse == 200 and "text/event-stream" in ctype_sse
        sse_raw = "".join(chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk) for chunk in stream_iter)
        assert "event: start" in sse_raw and "Omni gateway reply OK" in sse_raw and "event: stats" in sse_raw

        # Also verify standalone Omni Gateway direct SSE (`stream: true`) with Bearer token discipline!
        gw_sse_req = Request(
            f"http://127.0.0.1:{gw_port}/api/omni/chat",
            data=json.dumps({"prompt": "Factor semiprime", "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer omni-gw-secret"},
            method="POST",
        )
        with urlopen(gw_sse_req, timeout=10) as r_sse:
            assert "text/event-stream" in (r_sse.headers.get("Content-Type") or "")
            gw_sse_txt = r_sse.read().decode("utf-8")
        assert "event: start" in gw_sse_txt and "Omni gateway reply OK" in gw_sse_txt and "event: stats" in gw_sse_txt

        # Standalone Omni Gateway guards /api/omni/sleep against unguarded training (409) when base_model exists
        fake_model_dir = tmp_path / "fake-base-model"
        fake_model_dir.mkdir()
        (fake_model_dir / "model.safetensors").write_bytes(_fake_weight_file_bytes())  # must hold real weights to count
        gw_sleep_req = Request(
            f"http://127.0.0.1:{gw_port}/api/omni/sleep",
            data=json.dumps({"base_model_dir": str(fake_model_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Qwen-Token": "omni-gw-secret"},
            method="POST",
        )
        with pytest.raises(HTTPError) as sleep_exc:
            urlopen(gw_sleep_req, timeout=10)
        assert sleep_exc.value.code == 409
        sleep_exc.value.close()

        # SSRF defense: non-loopback omni_gateway_url is rejected!
        settings.set("omni_gateway_url", "http://169.254.169.254:80", tmp_path)
        code_ssrf, _, _ = app.handle("GET", "/api/omni/status", hdrs)
        assert code_ssrf == 503
    finally:
        gw.shutdown()
        gw.server_close()
        up.shutdown()
        up.server_close()


def test_5_and_7_serving_profile_defaults_honest_comment_and_4m_benchmark_gate() -> None:
    # Default profile must be the verified live 1-slot profile, NOT unmeasured 2-slot or 4M!
    default_prof = resolve_serve_profile()
    assert default_prof["name"] == "1m_1slot_q8"
    assert default_prof["parallel"] == 1 and default_prof["measured_on_spark"] is True
    assert LLAMA_SERVE_PROFILES["4m_1slot_q4"]["measured_on_spark"] is False
    assert LLAMA_SERVE_PROFILES["1.5m_2slot_q4v"]["measured_on_spark"] is False

    serve_txt = (REPO_ROOT / "deploy" / "serve-1m-vision.sh").read_text(encoding="utf-8")
    assert "PROFILE=${PROFILE:-1m_1slot_q8}" in serve_txt
    assert "1 slot x 1M context" in serve_txt
    assert "spark_benchmark_profiles.py" in serve_txt

    compose_txt = (REPO_ROOT / "docker" / "docker-compose.helix-ultimate.yml").read_text(encoding="utf-8")
    assert 'QWEN4_SERVE_PROFILE:-1m_1slot_q8' in compose_txt

    # Adoption gate refuses 4M and 2-slot without real live measurement!
    assert verify_profile_adoption_receipt("1m_1slot_q8", None)["eligible"] is True
    refused_4m = verify_profile_adoption_receipt("4m_1slot_q4", None)
    assert refused_4m["eligible"] is False and "missing_live_spark_benchmark_receipt" in refused_4m["reasons"]

    # Partial receipt (config says 4M, but server failed long_ctx_probe or had low RAM) is refused!
    bad_receipt = {
        "profiles": {
            "4m_1slot_q4": {
                "health_ok": True,
                "advertised_n_ctx": 1_048_576,
                "advertised_total_slots": 1,
                "mem_available_gib": 6.0,
                "decode_tps": 35.0,
                "greedy_exact_match": True,
                "long_ctx_probe_ok": False,
            },
            "1.5m_2slot_q4v": {
                "health_ok": True,
                "advertised_n_ctx": 786_432,
                "advertised_total_slots": 2,
                "mem_available_gib": 24.0,
                "decode_tps": 42.0,
                "greedy_exact_match": True,
                "parallel_probe_ok": True,
            },
        }
    }
    assert verify_profile_adoption_receipt("4m_1slot_q4", bad_receipt)["eligible"] is False
    assert verify_profile_adoption_receipt("1.5m_2slot_q4v", bad_receipt)["eligible"] is True

    # Benchmark command builder emits exact YaRN flags for 4M profile
    cmd_4m = build_llama_profile_command("4m_1slot_q4")
    assert "--rope-scaling" in cmd_4m and "yarn" in cmd_4m and "4194304" in cmd_4m


def test_6_automated_repo_artifact_and_node_b_learner_sync(tmp_path: Path) -> None:
    # 1. Verify learner restart helper only restarts active units when SHA advances
    restarted_cmds: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        restarted_cmds.append(cmd)
        if cmd[3] == "is-active":
            return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    no_chg = restart_node_b_units_if_changed("aaa", "aaa", dry_run=False, cmd_runner=fake_runner)
    assert no_chg["changed"] is False and restarted_cmds == []

    chg = restart_node_b_units_if_changed("aaa", "bbb", dry_run=False, cmd_runner=fake_runner)
    assert chg["changed"] is True and chg["ok"] is True
    assert chg["restarted"] == ["helix-split-brain-learner.service"]

    # 2. Verify bundle-sync & full-sync dry-run on an isolated git repo
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
    (repo / "a.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    b_rep = sync_repo_to_spark_via_bundle(repo, spark_host="nathanPC", dry_run=True)
    assert b_rep["ok"] is True and b_rep["action"] == "dry_run_bundle_ff_sync"
    assert "helix-split-brain-learner.service" in b_rep["restart_units"]

    f_rep = sync_node_a_to_b_full(repo, spark_host="nathanPC", dry_run=True)
    assert f_rep["ok"] is True and (repo / "state" / "sync" / "last_full_sync_receipt.json").is_file()

    # 3. Verify deploy/helix-sync.service and deploy/helix-sudoers wire learner refresh (strict LF!)
    sync_unit = (REPO_ROOT / "deploy" / "helix-sync.service").read_text(encoding="utf-8")
    assert "--restart-learner" in sync_unit
    sudoers = (REPO_ROOT / "deploy" / "helix-sudoers").read_text(encoding="utf-8")
    assert "helix-split-brain-learner.service" in sudoers
    assert (REPO_ROOT / "scripts" / "install_windows_sync_task.ps1").is_file()
