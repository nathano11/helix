"""Tests for HELIX deep self-awareness, live /health introspection, and audited self-editing.

Runs strictly on CPU with zero GPU access, using a mocked local loopback HTTP server
for /health and isolated temporary directories for all filesystem writes.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from qwen_learning import chat_tools, harness_tools, self_awareness

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockHealthServer:
    """Lightweight loopback HTTP server mocking serve_compressed_5090.py /health & /v1/models."""

    def __init__(self, health_payload: dict, models_payload: dict | None = None) -> None:
        self.health_payload = dict(health_payload)
        self.models_payload = models_payload
        self.health_hits = 0
        self.models_hits = 0
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path.split("?", 1)[0] in ("/health", "/healthz"):
                    parent.health_hits += 1
                    body = json.dumps(parent.health_payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.split("?", 1)[0] == "/v1/models" and parent.models_payload is not None:
                    parent.models_hits += 1
                    body = json.dumps(parent.models_payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockHealthServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _sample_5090_health() -> dict:
    return {
        "status": "ok",
        "version": "1.2.0",
        "runtime_backend": "native_qwen4_e8",
        "model_id": "Qwen4-35B-A3B-E8",
        "model_dir": "D:\\models\\Qwen4-35B-A3B-E8",
        "device": "cuda:0",
        "gpu_name": "NVIDIA GeForce RTX 5090",
        "cuda_available": True,
        "triton_available": True,
        "kv_mode": "fractal100m",
        "kv_tier": "10b",
        "kv_engine": "HelixTenBillionMemoryEngine+DynamicCache",
        "max_context_tokens": 10_000_000_000,
        "consolidated_blocks": 12,
        "evicted_bytes": 4096,
        "kv_pyramid": {
            "kv_engine": "HelixTenBillionMemoryEngine+DynamicCache",
            "max_context_tokens": 10_000_000_000,
            "levels": 5,
        },
        "num_layers": 40,
        "d_model": 2048,
        "vocab_size": 248320,
        "top_k": 8,
        "ple_shards_loaded": 16,
        "tokenizer_backend": "tiktoken_qwen4",
        "omni_attached": True,
        "omni_summary": {
            "checkpoint_dir": "state/release/helix-unified-omni-1.5b",
            "backbone_model_name": "Qwen/Qwen2.5-1.5B-Instruct",
            "nvfp4_ready": True,
            "cortical_tensor_count": 83,
            "cortical_bytes": 210_763_776,
            "modalities": ["text", "image", "video", "music", "voice", "3d"],
            "wild_cortex_gate": 0.125,
            "portable_config_valid": True,
        },
        "resident_weights_mb": 16435.2,
        "vram_allocated_mb": 17200.5,
        "vram_reserved_mb": 18432.0,
        "vram_peak_allocated_mb": 19100.0,
        "vram_total_mb": 32768.0,
        "gpu_temp_c": 54.0,
        "requests_served": 42,
        "tokens_generated": 9876,
        "deltanet_fused_layers": 30,
        "ple_gpu_triton_enabled": True,
    }


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LiveHealthAndManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self_awareness.clear_self_awareness_cache()
        self._tmp = tempfile.TemporaryDirectory(prefix="helix-sa-state-")
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(self_awareness.clear_self_awareness_cache)
        self.state_dir = Path(self._tmp.name)

    def test_live_health_parses_10b_context_backend_omni_gpu_and_breakthroughs(self) -> None:
        with _MockHealthServer(_sample_5090_health()) as srv:
            manifest = self_awareness.build_live_self_awareness_context(
                base_url=srv.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
                as_dict=True,
            )
            self.assertIsInstance(manifest, dict)
            self.assertTrue(manifest["live"])
            self.assertEqual(manifest["health"]["max_context_tokens"], 10_000_000_000)
            self.assertEqual(manifest["health"]["runtime_backend"], "native_qwen4_e8")
            self.assertTrue(manifest["health"]["omni_attached"])
            self.assertEqual(
                manifest["health"]["omni_modalities"],
                ["text", "image", "video", "music", "voice", "3d"],
            )
            self.assertEqual(manifest["hardware"]["gpu_name"], "NVIDIA GeForce RTX 5090")
            self.assertEqual(manifest["hardware"]["vram_total_mb"], 32768.0)
            self.assertEqual(manifest["hardware"]["gpu_temp_c"], 54.0)
            self.assertTrue(manifest["breakthroughs"]["exists"])
            self.assertGreaterEqual(manifest["breakthroughs"]["count"], 8)
            self.assertEqual(srv.health_hits, 1)

            # Second call hits cache (zero extra HTTP traffic) and stays byte-identical.
            prompt_1 = manifest["prompt_text"]
            prompt_2 = self_awareness.build_live_self_awareness_context(
                base_url=srv.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(srv.health_hits, 1)
            self.assertEqual(prompt_1, prompt_2)

            # Even if volatile server counters change and cache refreshes, prompt stays KV-prefix-identical!
            srv.health_payload["requests_served"] = 999
            srv.health_payload["tokens_generated"] = 555_555
            srv.health_payload["gpu_temp_c"] = 71.0
            prompt_3 = self_awareness.build_live_self_awareness_context(
                base_url=srv.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
                force_refresh=True,
            )
            self.assertEqual(srv.health_hits, 2)
            self.assertEqual(prompt_1, prompt_3)

    def test_minimal_llama_health_falls_back_to_models_endpoint(self) -> None:
        models = {
            "object": "list",
            "data": [{
                "id": "qwen4-35b-a3b",
                "max_context_tokens": 4_194_304,
                "helix": {"runtime_backend": "llama_cpp_spark", "omni_attached": True},
            }],
        }
        with _MockHealthServer({"status": "ok"}, models_payload=models) as srv:
            manifest = self_awareness.build_live_self_awareness_context(
                base_url=srv.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
                as_dict=True,
            )
            self.assertTrue(manifest["live"])
            self.assertEqual(manifest["health"]["max_context_tokens"], 4_194_304)
            self.assertEqual(manifest["health"]["runtime_backend"], "llama_cpp_spark")
            self.assertTrue(manifest["health"]["omni_attached"])
            self.assertEqual(srv.models_hits, 1)

    def test_unreachable_health_returns_clean_cached_fallback(self) -> None:
        dead_port = _unused_loopback_port()
        dead_url = f"http://127.0.0.1:{dead_port}"
        manifest = self_awareness.build_live_self_awareness_context(
            base_url=dead_url,
            state_dir=self.state_dir,
            repo_root=REPO_ROOT,
            timeout_s=0.2,
            as_dict=True,
        )
        self.assertFalse(manifest["live"])
        self.assertEqual(manifest["health"]["max_context_tokens"], 10_000_000_000)
        self.assertIn("Qwen4-35B-A3B-E8", manifest["prompt_text"])
        self.assertIn("10,000,000,000", manifest["prompt_text"])
        self.assertIn("HelixTenBillionMemoryEngine", manifest["prompt_text"])
        self.assertIn("harness_self_inspect", manifest["prompt_text"])

    def test_research_yourself_prompt_context_has_all_required_facts_and_instructions(self) -> None:
        with _MockHealthServer(_sample_5090_health()) as srv:
            sys_prompt = chat_tools.system_prompt(
                "operator",
                True,
                base_url=srv.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
            )
            for needle in (
                "Qwen4-35B-A3B-E8",
                "105.84 GiB -> 16.05 GiB",
                "NVIDIA GeForce RTX 5090",
                "10,000,000,000",
                "HelixTenBillionMemoryEngine",
                "text, image, video, music, voice, 3d",
                str(REPO_ROOT),
                "research yourself",
                "harness_self_inspect",
                "harness_self_edit_env",
                "docs/BREAKTHROUGHS_LEDGER.md",
            ):
                with self.subTest(needle=needle):
                    self.assertIn(needle, sys_prompt)
            # Prompt stays byte-identical on repeat calls for KV prefix reuse.
            self.assertEqual(
                sys_prompt,
                chat_tools.system_prompt(
                    "operator",
                    True,
                    base_url=srv.base_url,
                    state_dir=self.state_dir,
                    repo_root=REPO_ROOT,
                ),
            )

    def test_omni_capabilities_and_modality_routing_covers_all_six_modalities_attached_and_detached(self) -> None:
        from qwen_learning.prompts import CHAT_TOOL_RULES

        self.assertIn("[OMNI CAPABILITIES & MODALITY ROUTING]", CHAT_TOOL_RULES)
        self.assertIn("harness_generate_3d", CHAT_TOOL_RULES)

        # 1. Attached Unified Omni Cortex (omni_attached=True, nvfp4_ready=True)
        with _MockHealthServer(_sample_5090_health()) as srv:
            manifest = self_awareness.build_live_self_awareness_context(
                base_url=srv.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
                as_dict=True,
            )
            prompt_text = manifest["prompt_text"]
            omni_caps = manifest["omni_capabilities"]
            self.assertTrue(omni_caps["omni_attached"])
            self.assertTrue(omni_caps["nvfp4_ready"])
            self.assertEqual(
                omni_caps["active_modalities"],
                ["text", "image", "video", "music", "voice", "3d"],
            )
            routing = omni_caps["routing"]
            expected_routes = {
                "text": ("active_omni", "native_backbone"),
                "image": ("active_omni", "harness_generate_image"),
                "video": ("active_omni", "harness_generate_video"),
                "music": ("active_omni", "harness_generate_music"),
                "voice": ("active_omni", "harness_speak"),
                "3d": ("active_omni", "harness_generate_3d"),
                "multi_modal": ("active_omni", "harness_omni_generate"),
                "self_research": ("harness_available", "harness_self_inspect"),
                "self_edit": ("operator_only", "harness_self_edit_env"),
            }
            for key, (exp_status, exp_tool) in expected_routes.items():
                with self.subTest(attached_route=key):
                    self.assertEqual(routing[key]["status"], exp_status)
                    self.assertEqual(routing[key]["tool"], exp_tool)

            for marker in (
                "[OMNI CAPABILITIES & MODALITY ROUTING]",
                "LIVE ATTACHED",
                "omni_attached=True",
                "nvfp4_ready=True",
                "text [active_omni] -> native_backbone",
                "image [active_omni] -> harness_generate_image",
                "video [active_omni] -> harness_generate_video",
                "music [active_omni] -> harness_generate_music",
                "voice [active_omni] -> harness_speak",
                "/api/voice/identity",
                "3d [active_omni] -> harness_generate_3d",
                ".glb/.obj",
                "multi-modal (joint Omni) [active_omni] -> harness_omni_generate",
                "self-research [harness_available] -> harness_self_inspect",
                "self-editing [operator_only] -> harness_self_edit_env",
            ):
                with self.subTest(marker=marker):
                    self.assertIn(marker, prompt_text)

            # Architecture scope of SelfInspectTool also exposes structured omni_capabilities.
            arch = self_awareness.SelfInspectTool(
                base_url=srv.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
            ).run(scope="architecture")
            self.assertTrue(arch["ok"])
            self.assertEqual(arch["architecture"]["omni_capabilities"]["active_modalities"], omni_caps["active_modalities"])

        # 2. Honest detached status (omni_attached=False on live /health)
        detached_payload = _sample_5090_health()
        detached_payload["omni_attached"] = False
        detached_payload["omni_summary"] = None
        with _MockHealthServer(detached_payload) as srv_off:
            detached = self_awareness.build_live_self_awareness_context(
                base_url=srv_off.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
                force_refresh=True,
                as_dict=True,
            )
            self.assertFalse(detached["omni_capabilities"]["omni_attached"])
            self.assertFalse(detached["omni_capabilities"]["nvfp4_ready"])
            self.assertEqual(detached["omni_capabilities"]["active_modalities"], [])
            self.assertIn("[OMNI CAPABILITIES & MODALITY ROUTING]", detached["prompt_text"])
            self.assertIn("omni_attached=False", detached["prompt_text"])
            self.assertNotIn("LIVE ATTACHED", detached["prompt_text"])
            # Registered harness tools remain honestly callable via fallbacks.
            for mod in ("image", "video", "music", "voice", "3d"):
                with self.subTest(detached_mod=mod):
                    self.assertEqual(detached["omni_capabilities"]["routing"][mod]["status"], "harness_available")


class SelfInspectToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self_awareness.clear_self_awareness_cache()
        self._tmp = tempfile.TemporaryDirectory(prefix="helix-inspect-")
        self.addCleanup(self._tmp.cleanup)
        self.state_dir = Path(self._tmp.name)

    def test_all_scopes_return_structured_ground_truth(self) -> None:
        with _MockHealthServer(_sample_5090_health()) as srv:
            tool = self_awareness.SelfInspectTool(
                base_url=srv.base_url,
                state_dir=self.state_dir,
                repo_root=REPO_ROOT,
            )
            for scope in self_awareness.VALID_INSPECT_SCOPES:
                with self.subTest(scope=scope):
                    res = tool.run(scope=scope)
                    self.assertTrue(res["ok"])
                    self.assertNotIn("error", res)
                    self.assertEqual(res["scope"], scope)

            full = tool.run(scope="all")
            self.assertEqual(full["health"]["max_context_tokens"], 10_000_000_000)
            self.assertEqual(full["health"]["runtime_backend"], "native_qwen4_e8")
            self.assertTrue(full["health"]["omni_attached"])
            self.assertEqual(full["hardware"]["gpu_name"], "NVIDIA GeForce RTX 5090")
            self.assertEqual(full["architecture"]["num_layers"], 40)
            self.assertEqual(full["context"]["max_context_tokens"], 10_000_000_000)
            self.assertEqual(full["context"]["kv_tier"], "10b")
            self.assertGreaterEqual(full["breakthroughs"]["count"], 8)
            self.assertGreater(full["codebase"]["counts"]["qwen_learning_py"], 50)
            self.assertIn("settings_health", full["config"])
            self.assertIn("manifest_text", full)

    def test_codebase_read_file_and_search_code_and_boundary_safety(self) -> None:
        tool = self_awareness.SelfInspectTool(
            base_url="offline",
            state_dir=self.state_dir,
            repo_root=REPO_ROOT,
        )
        read_res = tool.run(
            scope="codebase",
            path="qwen_learning/prompts.py",
            start_line=1,
            end_line=25,
        )
        self.assertTrue(read_res["ok"])
        file_read = read_res["codebase"]["file_read"]
        self.assertTrue(file_read["ok"])
        self.assertIn("SYSTEM_PROMPT", file_read["content"])

        search_res = tool.run(
            scope="codebase",
            query="HelixTenBillionMemoryEngine",
            max_matches=10,
        )
        self.assertTrue(search_res["ok"])
        cs = search_res["codebase"]["code_search"]
        self.assertTrue(cs["ok"])
        self.assertGreater(cs["match_count"], 0)

        # Traversal & external Reimann reads must fail closed!
        for bad_path in ("../../outside.txt", "C:\\code\\Reimann\\README.md", "/etc/passwd"):
            with self.subTest(bad_path=bad_path):
                refused = tool.run(scope="codebase", path=bad_path)
                self.assertFalse(refused["ok"])
                self.assertIn("error", refused)

        bad_scope = tool.run(scope="invalid_scope")
        self.assertFalse(bad_scope["ok"])
        self.assertIn("allowed_scopes", bad_scope)

    def test_harness_and_chat_tool_dispatch_for_self_inspect(self) -> None:
        with _MockHealthServer(_sample_5090_health()) as srv:
            wf = SimpleNamespace(client=SimpleNamespace(base_url=srv.base_url))
            res = harness_tools.execute_harness_tool(
                "harness_self_inspect",
                {"scope": "context"},
                state_dir=str(self.state_dir),
                memory=None,
                workflow=wf,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["context"]["max_context_tokens"], 10_000_000_000)

            # Member role IS allowed read-only self_inspect via chat_tools.
            self.assertIsNone(chat_tools.admit("harness_self_inspect", {"scope": "health"}, "member"))
            outcome = chat_tools.run_tool_call(
                {
                    "id": "call-inspect-1",
                    "type": "function",
                    "function": {"name": "harness_self_inspect", "arguments": json.dumps({"scope": "health"})},
                },
                role="member",
                state_dir=self.state_dir,
                workflow=wf,
            )
            self.assertTrue(outcome["ok"])
            parsed = json.loads(outcome["content"])
            self.assertEqual(parsed["health"]["runtime_backend"], "native_qwen4_e8")

            # SSRF guard: non-loopback base_url override in model arguments is refused!
            ssrf = harness_tools.execute_harness_tool(
                "harness_self_inspect",
                {"scope": "health", "base_url": "http://169.254.169.254"},
                state_dir=str(self.state_dir),
                memory=None,
            )
            self.assertFalse(ssrf["ok"])
            self.assertIn("loopback", ssrf["error"].lower())


class SelfEnvEditToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self_awareness.clear_self_awareness_cache()
        self._outer = tempfile.TemporaryDirectory(prefix="helix-edit-outer-")
        self.addCleanup(self._outer.cleanup)
        self.outer = Path(self._outer.name)
        self.repo = self.outer / "fake_repo"
        self.state = self.outer / "fake_state"
        self.outside = self.outer / "outside_dir"
        (self.repo / "qwen_learning").mkdir(parents=True)
        (self.repo / "tests").mkdir(parents=True)
        (self.repo / "docs").mkdir(parents=True)
        self.state.mkdir(parents=True)
        self.outside.mkdir(parents=True)

        self.sample_py = self.repo / "qwen_learning" / "sample_mod.py"
        self.sample_py.write_bytes(b'VALUE = "alpha"\r\nCOUNT = 1\r\n')
        self.outside_file = self.outside / "secret.txt"
        self.outside_file.write_text("DO NOT TOUCH\n", encoding="utf-8")

        self.editor = self_awareness.SelfEnvEditTool(
            state_dir=self.state,
            repo_root=self.repo,
            base_url="offline",
            actor="test_operator",
        )

    def _read_audit(self) -> list[dict]:
        log_p = self.state / "self_edits.jsonl"
        if not log_p.is_file():
            return []
        return [json.loads(line) for line in log_p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_read_and_update_setting_with_backup_and_audit(self) -> None:
        cfg = self.editor.run("read_config")
        self.assertTrue(cfg["ok"])
        self.assertIn("key_settings", cfg["config"])

        first = self.editor.run("update_setting", name="chat_tool_rounds", value=8)
        self.assertTrue(first["ok"])
        self.assertEqual(first["setting"]["value"], 8)
        self.assertTrue(Path(first["audit_log"]).is_file())

        # Second update backs up existing settings.json atomically.
        second = self.editor.run("update_setting", name="chat_tool_rounds", value=10)
        self.assertTrue(second["ok"])
        self.assertIsNotNone(second["backup_path"])
        bak = Path(second["backup_path"])
        self.assertTrue(bak.is_file())
        self.assertEqual(json.loads(bak.read_text(encoding="utf-8"))["overrides"]["chat_tool_rounds"], 8)

        # Prompt override update is stored in state_dir and surfaced in manifest!
        ov = self.editor.run("update_setting", name="system_prompt_override", value="Always cite exact line numbers.")
        self.assertTrue(ov["ok"])
        manifest_text = self_awareness.build_live_self_awareness_context(
            base_url="offline",
            state_dir=self.state,
            repo_root=self.repo,
            force_refresh=True,
        )
        self.assertIn("Always cite exact line numbers.", manifest_text)

        # Operator-only security settings and secrets are refused.
        for sensitive in ("remote_exec_auto", "wallet_enabled", "wallet_wif", "smtp_password", "ui_token"):
            with self.subTest(sensitive=sensitive):
                refused = self.editor.run("update_setting", name=sensitive, value="on")
                self.assertFalse(refused["ok"])
                self.assertIn("error", refused)

        entries = self._read_audit()
        self.assertGreaterEqual(len(entries), 4)
        self.assertTrue(any(e["action"] == "update_setting" and e["ok"] for e in entries))
        self.assertTrue(any(e["action"] == "update_setting" and e["refused"] for e in entries))

    def test_patch_file_and_write_file_create_atomic_backup_lf_and_audit(self) -> None:
        raw_before = self.sample_py.read_bytes()
        patched = self.editor.run(
            "patch_file",
            path="qwen_learning/sample_mod.py",
            old_text='VALUE = "alpha"',
            new_text='VALUE = "beta"',
        )
        self.assertTrue(patched["ok"])
        self.assertEqual(patched["replacements"], 1)
        self.assertIn('-VALUE = "alpha"', patched["diff"])
        self.assertIn('+VALUE = "beta"', patched["diff"])

        # Strict LF enforced even when original had CRLF!
        raw_after = self.sample_py.read_bytes()
        self.assertNotIn(b"\r", raw_after)
        self.assertEqual(raw_after, b'VALUE = "beta"\nCOUNT = 1\n')

        # Atomic backup holds exact pre-patch bytes.
        bak_path = Path(patched["backup_path"])
        self.assertTrue(bak_path.is_file())
        self.assertEqual(bak_path.read_bytes(), raw_before)

        # write_file creates new file, honors overwrite=False, and backs up when overwriting.
        w1 = self.editor.run(
            "write_file",
            path="qwen_learning/new_helper.py",
            content="def ping():\r\n    return 'pong'\r\n",
            overwrite=False,
        )
        self.assertTrue(w1["ok"])
        self.assertFalse(w1["existed"])
        self.assertIsNone(w1["backup_path"])
        new_p = self.repo / "qwen_learning" / "new_helper.py"
        self.assertNotIn(b"\r", new_p.read_bytes())

        w_blocked = self.editor.run(
            "write_file",
            path="qwen_learning/new_helper.py",
            content="blocked\n",
            overwrite=False,
        )
        self.assertFalse(w_blocked["ok"])

        w2 = self.editor.run(
            "write_file",
            path="qwen_learning/new_helper.py",
            content="def ping():\n    return 'pong2'\n",
            overwrite=True,
        )
        self.assertTrue(w2["ok"])
        self.assertTrue(w2["existed"])
        self.assertTrue(Path(w2["backup_path"]).is_file())
        self.assertEqual(Path(w2["backup_path"]).read_text(encoding="utf-8"), "def ping():\n    return 'pong'\n")

        # Audit log records every mutation cleanly in state/.../self_edits.jsonl.
        entries = self._read_audit()
        self.assertTrue(any(e["action"] == "patch_file" and e["ok"] and e["backup_path"] for e in entries))
        self.assertTrue(any(e["action"] == "write_file" and e["ok"] and e["backup_path"] for e in entries))

    def test_run_check_syntax_and_lf_hygiene(self) -> None:
        good = self.editor.run("write_file", path="qwen_learning/ok_mod.py", content="X = 1\n")
        self.assertTrue(good["ok"])
        chk_ok = self.editor.run("run_check", check="syntax", path="qwen_learning/ok_mod.py")
        self.assertTrue(chk_ok["ok"])
        self.assertTrue(chk_ok["ast_valid"])
        self.assertEqual(chk_ok["cr_bytes"], 0)
        self.assertEqual(chk_ok["unregistered_tokens"], [])

        # Unregistered HELIX_ token fails syntax/hygiene check!
        bad_tok_p = self.repo / "qwen_learning" / "bad_tok.py"
        bad_tok_p.write_text('NAME = "' + 'HELIX' + '_UNREGISTERED_FAKE_TEST_TOKEN"\n', encoding="utf-8")
        chk_bad = self.editor.run("run_check", check="syntax", path="qwen_learning/bad_tok.py")
        self.assertFalse(chk_bad["ok"])
        self.assertIn("HELIX" + "_UNREGISTERED_FAKE_TEST_TOKEN", chk_bad["unregistered_tokens"])

        # CRLF fails lf_hygiene!
        crlf_p = self.repo / "qwen_learning" / "crlf_mod.py"
        crlf_p.write_bytes(b"A = 1\r\n")
        chk_lf = self.editor.run("run_check", check="lf_hygiene", path="qwen_learning/crlf_mod.py")
        self.assertFalse(chk_lf["ok"])
        self.assertEqual(chk_lf["cr_bytes"], 1)

        # pytest check refuses files outside repo_root/tests!
        chk_pt = self.editor.run("run_check", check="pytest", path="qwen_learning/ok_mod.py")
        self.assertFalse(chk_pt["ok"])

    def test_fails_closed_on_path_traversal_external_reimann_and_protected_files(self) -> None:
        forbidden_targets = [
            "../outside_dir/secret.txt",
            str(self.outside_file),
            "C:\\code\\Reimann\\README.md",
            "C:\\Windows\\System32\\drivers\\etc\\hosts",
            "/etc/passwd",
            "\\\\server\\share\\evil.txt",
            ".git/config",
            ".env",
            "users.json",
            "self_edits.jsonl",
            "qwen_learning/NUL",
        ]
        for bad in forbidden_targets:
            with self.subTest(bad=bad):
                w = self.editor.run("write_file", path=bad, content="pwned\n")
                self.assertFalse(w["ok"])
                self.assertIn("error", w)

                p = self.editor.run("patch_file", path=bad, old_text="DO NOT", new_text="PWNED")
                self.assertFalse(p["ok"])
                self.assertIn("error", p)

        # External file must be 100% untouched!
        self.assertEqual(self.outside_file.read_text(encoding="utf-8"), "DO NOT TOUCH\n")

        # Untrusted tool arguments via __call__ CANNOT smuggle repo_root or state_dir!
        smuggled = self.editor({
            "action": "write_file",
            "repo_root": str(self.outside),
            "state_dir": str(self.outside),
            "path": "secret.txt",
            "content": "smuggled\n",
        })
        self.assertEqual(self.outside_file.read_text(encoding="utf-8"), "DO NOT TOUCH\n")
        if smuggled["ok"]:
            # If relative 'secret.txt' wrote anywhere, it MUST be inside self.repo, NEVER self.outside!
            self.assertTrue(Path(smuggled["path"]).resolve().is_relative_to(self.repo.resolve()))

        # Member role is strictly refused harness_self_edit_env via chat_tools!
        self.assertEqual(
            chat_tools.admit("harness_self_edit_env", {"action": "read_config"}, "member"),
            chat_tools.OPERATOR_ONLY,
        )
        self.assertIsNone(
            chat_tools.admit("harness_self_edit_env", {"action": "read_config"}, "operator"),
        )


class HygieneAndZeroHeavyImportTests(unittest.TestCase):
    def test_fresh_subprocess_import_loads_zero_heavy_ml_packages(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import sys; import qwen_learning.self_awareness; "
            "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
            "print(','.join(heavy))"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "")

    def test_strict_lf_on_new_and_touched_files(self) -> None:
        for rel in (
            "qwen_learning/self_awareness.py",
            "qwen_learning/prompts.py",
            "qwen_learning/chat_tools.py",
            "qwen_learning/harness_tools.py",
            "qwen_learning/workflow.py",
            "tests/test_self_awareness.py",
        ):
            raw = (REPO_ROOT / rel).read_bytes()
            with self.subTest(file=rel):
                self.assertEqual(raw.count(b"\r"), 0, f"{rel} contains CR bytes!")


if __name__ == "__main__":
    unittest.main()
