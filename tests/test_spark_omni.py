"""Tests for SparkOmniBrain 1M-Context 128 GB Budget Compiler & Omni-Model Harness."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

from qwen_learning.omni_harness import (
    OmniAttachment,
    OmniHarnessOrchestrator,
    OmniTurnRequest,
    create_omni_http_handler,
    normalize_omni_turn,
    omni_harness_tools_schema,
)
from qwen_learning.spark_omni_brain import (
    SPARK_OMNI_PROFILES,
    build_spark_1m_serve_command,
    compile_spark_omni_manifest,
    compute_qwen4_kv_and_state_gb,
    compute_spark_1m_budget,
)


class TestSparkOmniBrain(unittest.TestCase):
    def test_qwen4_1m_kv_and_all_three_spark_128gb_profiles_fit_with_headroom(self) -> None:
        kv_opt = compute_qwen4_kv_and_state_gb(1_048_576, kv_k_type="q8_0", kv_v_type="q4_0", concurrent_slots=1)
        # 10 full-attn layers x 2 KV heads x 256 dim -> ~8.125 GiB KV + 30 MB DeltaNet + 1.25 GiB DSA = ~9.41 GiB
        self.assertLess(kv_opt["total_context_memory_gb"], 10.5)
        self.assertGreater(kv_opt["kv_compression_vs_fp16"], 2.3)

        for prof_name in SPARK_OMNI_PROFILES:
            b = compute_spark_1m_budget(prof_name, spark_ram_gb=128.0)
            self.assertTrue(b["fits_spark_128gb"], f"Profile {prof_name} did not fit 128 GB: {b}")
            self.assertGreater(b["free_headroom_gb"], 40.0)
            cmd = build_spark_1m_serve_command(prof_name)
            self.assertIn("--ctx-size", cmd)
            self.assertIn("--flash-attn", cmd)

    def test_compile_manifest_and_omni_turn_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep = compile_spark_omni_manifest(td)
            self.assertTrue(rep["all_profiles_fit_128gb"])
            self.assertTrue(Path(rep["manifest_path"]).is_file())

            # Create tiny local PNG to test inline base64 data URI encoding
            img_p = Path(td) / "tiny.png"
            img_p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
            big_n = "123456789012345678901234567890123456789012345678901234567890"
            turn = OmniTurnRequest(
                prompt="Inspect image, reconstruct 3D mesh, narrate voice, and factor N.",
                attachments=[
                    OmniAttachment(kind="image", uri=str(img_p)),
                    OmniAttachment(kind="mesh_3d", uri="asset.glb", metadata={"faces": 12000}),
                    OmniAttachment(kind="math_exact", uri=big_n),
                ],
                context_tokens_used=524_288,
            )
            norm = normalize_omni_turn(turn)
            self.assertEqual(norm["input_modalities"], ["image", "math_exact", "mesh_3d", "text"])
            self.assertEqual(len(norm["out_of_band_handles"]), 1)
            parts = norm["messages"][1]["content"]
            self.assertTrue(any(p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/png;base64,") for p in parts))
            # Exact big integer must survive intact with zero float truncation!
            self.assertTrue(any(big_n in str(p.get("text", "")) for p in parts))

    def test_omni_harness_plan_dispatch_and_http_gateway(self) -> None:
        tools = omni_harness_tools_schema()
        self.assertEqual(len(tools), 8)
        for t in tools:
            self.assertEqual(t["type"], "function")
            self.assertIn("name", t["function"])

        with tempfile.TemporaryDirectory() as td:
            orch = OmniHarnessOrchestrator(td)
            plan = orch.plan_turn(
                OmniTurnRequest(
                    prompt="Generate a 1024px image, convert to 3D mesh, and factor a 180-bit semiprime with GNFS.",
                    context_tokens_used=1_000_000,
                    spark_profile="spark_full_omni_video_1m",
                )
            )
            self.assertIn("image_gen", plan["active_modalities"])
            self.assertIn("spatial_3d", plan["active_modalities"])
            self.assertIn("frontier_math", plan["active_modalities"])
            self.assertTrue(plan["spark_1m_budget"]["fits_128gb"])

            # Budget tool executes cleanly; offline media tools abstain honestly (never hallucinate!)
            b_res = orch.dispatch_tool("omni_spark_context_plan", {"profile": "spark_balanced_1m"})
            self.assertTrue(b_res["ok"])
            self.assertTrue(b_res["budget"]["fits_spark_128gb"])
            img_res = orch.dispatch_tool("omni_image_generate", {"prompt": "cyberpunk owl"})
            self.assertFalse(img_res["available"])

            # Live stdlib HTTP Omni Gateway smoke on ephemeral port
            server = ThreadingHTTPServer(("127.0.0.1", 0), create_omni_http_handler(td))
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/omni/budget", timeout=5) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(data["spark_balanced_1m"]["fits_spark_128gb"])
                req = Request(
                    f"http://127.0.0.1:{port}/api/omni/plan",
                    data=json.dumps({"prompt": "Speak this summary and compose 110 BPM music"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=5) as r:
                    pdata = json.loads(r.read().decode("utf-8"))
                    self.assertIn("audio_tts", pdata["active_modalities"])
                    self.assertIn("audio_music", pdata["active_modalities"])
            finally:
                server.shutdown()
                server.server_close()

    def test_omni_closed_loop_execute_chat_with_mock_qwen4_tool_call(self) -> None:
        from http.server import BaseHTTPRequestHandler

        calls = {"n": 0}

        class _MockQwen4Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _body = json.loads(self.rfile.read(length).decode("utf-8"))
                calls["n"] += 1
                if calls["n"] == 1:
                    resp = {
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "omni_spark_context_plan",
                                        "arguments": json.dumps({"profile": "spark_balanced_1m"}),
                                    },
                                }],
                            }
                        }]
                    }
                else:
                    resp = {
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": "Verified: spark_balanced_1m fits 1M context in 57.06 GB.",
                            }
                        }]
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockQwen4Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                orch = OmniHarnessOrchestrator(td)
                res = orch.execute_chat(
                    OmniTurnRequest(prompt="Check if 1M context fits on DGX Spark 128 GB."),
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model="helix-spark-omni",
                )
                self.assertTrue(res["ok"])
                self.assertEqual(len(res["tool_trace"]), 1)
                self.assertEqual(res["tool_trace"][0]["tool"], "omni_spark_context_plan")
                self.assertTrue(res["tool_trace"][0]["result"]["budget"]["fits_spark_128gb"])
                self.assertIn("57.06", res["content"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
