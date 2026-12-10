"""Wave 47D Tests: Dual-Blackwell Cluster Virtual-VRAM Fabric
(`qwen_learning/blackwell_cluster_vvram_fabric.py`).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` VRAM) and live RTX 5090 CUDA
(`sm_120a`, strictly `< 256 MiB` peak VRAM so live `:8000` remains 100% untouched):
  1. Hygiene & Lazy Imports: strict LF (`CR=0`), trailing LF, zero unregistered env tokens,
     zero top-level heavy imports (`torch`, `numpy`, `triton`, `transformers`, `zstandard`, `lz4`)
     verified via AST AND fresh subprocess.
  2. Dual-Blackwell `4.22 TiB` (`4,324 GiB`) cluster node topology & HLX v5 + Wave 45F + Wave 46A
     lazy cross-checks.
  3. `HLXV` zero-copy binary framing protocol: `raw`, `lz4` (native + pure-Python LZ4-block),
     `zlib`, `zstd`/`auto` bit-exact roundtrips, dual SHA-256 verification, fail-closed HMAC auth
     token enforcement, anti-zip-bomb caps, and tamper rejection.
  4. Automatic daytime-safe token-bucket Mbps governor (deterministic schedule + live loopback
     bandwidth cap compliance).
  5. Optimal Dual-Machine Split-Execution Planner (`plan_dual_blackwell_execution` +
     `compute_kv_transfer_vs_recompute`) across Mode 1 (Independent Separate Ports `:8094/:8000` +
     `:8095/:8001`), Mode 2 (Disaggregated Prefill / Giant KV Vault), and Mode 3 (`Kimi-K3.1-Pro
     1T-A32B` Cooperative Split vs Activation Pipeline Split vs Standalone Spark 4-Tier NVMe).
  6. Real Loopback `ClusterVVRAMNodeServer <-> ClusterVVRAMClient`: bit-exact `0.0` diff slab + KV
     + SpeedPack transfers, Wave 46A `.hlx_vram` NVMe spillover, async batched prefetch into local
     Pinned UVA cache, signed HLX v5 cost table sync, tamper/auth rejection, automatic graceful
     offline fallback, and drop-in `attach_to_qwen4_runtime` + `telemetry()`.
  7. Live RTX 5090 CUDA Proof (`< 256 MiB` peak VRAM): real loopback Server <-> Client -> Wave 45F
     Pinned UVA Cache (`0 B` GPU VRAM!) -> RTX 5090 CUDA BF16/FP8/LUT2 slab + KV tensor roundtrip
     with `0.0` bit-exact diff!
"""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest

from qwen_learning.blackwell_cluster_vvram_fabric import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CODEC_LZ4,
    CODEC_RAW,
    CODEC_ZLIB,
    COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_GB,
    COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_TIB,
    FLAG_AUTH_HMAC,
    HLXV_HEADER_SIZE,
    HLXV_MAGIC,
    MAX_GPU_BENCH_VRAM_BYTES,
    MODE_DISAGGREGATED_PREFILL_KV,
    MODE_GIANT_1T_COOPERATIVE,
    MODE_INDEPENDENT_PORTS,
    MSG_GET_SLAB,
    MSG_PING,
    MSG_PUT_SLAB,
    NODE_DGX_SPARK_GB10,
    NODE_RTX5090_PC,
    PC_RTX5090_ENGINE_PORT,
    PC_RTX5090_UI_PORT,
    SPARK_GB10_ENGINE_PORT,
    SPARK_GB10_UI_PORT,
    VERSION,
    BlackwellClusterVirtualVRAMFabric,
    ClusterVVRAMAuthError,
    ClusterVVRAMBudgetError,
    ClusterVVRAMClient,
    ClusterVVRAMIntegrityError,
    ClusterVVRAMNodeServer,
    ClusterVVRAMNotFoundError,
    ClusterVVRAMPeerOfflineError,
    ClusterVVRAMProtocolError,
    DaytimeSafeTokenBucket,
    LocalPinnedUVASlabCache,
    _HLXV_HEADER_PREFIX_STRUCT,
    _lz4_block_compress_pure,
    _lz4_block_decompress_pure,
    attach_to_qwen4_runtime,
    available_wire_codecs,
    compress_wire_payload,
    compute_kv_transfer_vs_recompute,
    decode_hlxv_frame,
    decompress_wire_payload,
    deserialize_tensor_from_bytes,
    encode_hlxv_frame,
    plan_dual_blackwell_execution,
    run_cluster_vvram_loopback_benchmark,
    serialize_tensor_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_cluster_vvram_fabric.py"
TEST_FILE = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")
TEST_AUTH_TOKEN = "wave47d-dual-blackwell-secret-token-2026"


def _cuda_live_available() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None and raw.strip().lower() in ("", "-1", "none", "void", "nodevfiles"):
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# =============================================================================
# 1. File Hygiene, Strictly Lazy Imports & 4.22 TiB Cluster Topology
# =============================================================================
class HygieneAndTopologyTests(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
        mod_text = MODULE_FILE.read_text(encoding="utf-8")
        self.assertEqual(ENV_TOKEN_RE.findall(mod_text), [])

    def test_zero_top_level_heavy_imports_ast_and_subprocess(self) -> None:
        tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
        forbidden = {"torch", "numpy", "triton", "transformers", "scipy", "zstandard", "lz4"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import json, sys; "
            "import qwen_learning; "
            "before = set(sys.modules); "
            "import qwen_learning.blackwell_cluster_vvram_fabric as m; "
            "added = set(sys.modules) - before; "
            "bad_global = [k for k in ('torch','triton','transformers','scipy','zstandard','lz4') if k in sys.modules]; "
            "bad_added = [k for k in ('torch','numpy','triton','transformers','scipy','zstandard','lz4') if k in added]; "
            "print(json.dumps({'bad_global': bad_global, 'bad_added': bad_added, 'version': m.VERSION}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout.strip())
        self.assertEqual(res["bad_global"], [], f"Unexpected global heavy imports: {res['bad_global']}")
        self.assertEqual(res["bad_added"], [], f"Unexpected module heavy imports: {res['bad_added']}")
        self.assertEqual(res["version"], VERSION)

    def test_combined_422_tib_dual_blackwell_pool(self) -> None:
        self.assertEqual(NODE_RTX5090_PC.arch, ARCH_RTX5090)
        self.assertEqual(NODE_DGX_SPARK_GB10.arch, ARCH_DGX_SPARK)
        self.assertAlmostEqual(NODE_RTX5090_PC.total_usable_virtual_vram_gb, 2168.0, places=2)
        self.assertAlmostEqual(NODE_DGX_SPARK_GB10.total_usable_virtual_vram_gb, 2156.0, places=2)
        self.assertAlmostEqual(COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_GB, 4324.0, places=2)
        self.assertAlmostEqual(COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_TIB, 4.22, places=2)
        self.assertEqual(NODE_RTX5090_PC.default_ui_port, PC_RTX5090_UI_PORT)
        self.assertEqual(NODE_RTX5090_PC.default_engine_port, PC_RTX5090_ENGINE_PORT)
        self.assertEqual(NODE_DGX_SPARK_GB10.default_ui_port, SPARK_GB10_UI_PORT)
        self.assertEqual(NODE_DGX_SPARK_GB10.default_engine_port, SPARK_GB10_ENGINE_PORT)


# =============================================================================
# 2. HLXV Wire Protocol, Codecs, Dual SHA-256 & Fail-Closed Auth
# =============================================================================
class WireProtocolAndCodecTests(unittest.TestCase):
    def test_pure_lz4_block_edge_cases_bit_exact(self) -> None:
        cases = [
            b"",
            b"A",
            b"hello world!",
            b"0123456789abc",
            b"A" * 65536,  # RLE overlapping match!
            (b"Blackwell-HLXV-KV-Page-" * 512) + bytes(range(256)) * 16,
            hashlib.sha512(b"seed").digest() * 200,
        ]
        for raw in cases:
            comp = _lz4_block_compress_pure(raw)
            rec = _lz4_block_decompress_pure(comp, len(raw))
            self.assertEqual(rec, raw)

        # Anti-zip-bomb bound check
        comp_big = _lz4_block_compress_pure(b"Z" * 8192)
        with self.assertRaises(ClusterVVRAMProtocolError):
            _lz4_block_decompress_pure(comp_big, 1024)

    def test_hlxv_frame_roundtrip_all_codecs_and_auto_raw_bypass(self) -> None:
        structured = (b'{"layer":12,"expert":44,"kv_scale":0.03125}\n' * 300)
        for codec in ("raw", "lz4", "zlib", "zstd", "auto"):
            frame, cc, wlen, msha, psha = encode_hlxv_frame(
                MSG_PUT_SLAB,
                auth_token=TEST_AUTH_TOKEN,
                seq_id=7,
                meta={"slab_id": f"s_{codec}", "quant_format": "lut2"},
                payload=structured,
                codec=codec,
            )
            dec = decode_hlxv_frame(frame, auth_token=TEST_AUTH_TOKEN)
            self.assertEqual(dec.msg_type, MSG_PUT_SLAB)
            self.assertEqual(dec.seq_id, 7)
            self.assertEqual(dec.codec_code, cc)
            self.assertEqual(dec.wire_payload_len, wlen)
            self.assertEqual(dec.payload, structured)
            self.assertEqual(dec.meta_sha256_hex, msha)
            self.assertEqual(dec.payload_sha256_hex, psha)
            if codec != "raw":
                self.assertGreater(dec.compression_ratio, 3.0)

        # High-entropy incompressible payload automatically bypasses compression -> CODEC_RAW
        incomp = b"".join(hashlib.sha256(f"blk-{i}".encode()).digest() for i in range(128))
        cc_auto, wire_auto = compress_wire_payload(incomp, codec="auto", allow_raw_bypass=True)
        self.assertEqual(cc_auto, CODEC_RAW)
        self.assertEqual(bytes(wire_auto), incomp)
        self.assertEqual(decompress_wire_payload(wire_auto, CODEC_RAW, len(incomp)), incomp)

        codecs_map = available_wire_codecs()
        self.assertIn("raw", codecs_map)
        self.assertIn("lz4", codecs_map)
        self.assertIn("zstd", codecs_map)

    def test_fail_closed_auth_and_dual_sha256_tamper_rejection(self) -> None:
        # Reject empty/missing/short auth tokens
        for bad_tok in (None, "", "   ", "short"):
            with self.assertRaises(ClusterVVRAMAuthError):
                encode_hlxv_frame(MSG_PING, auth_token=bad_tok)  # type: ignore[arg-type]

        payload = b"bit-exact-fp8-slab-payload-" * 64
        frame, *_ = encode_hlxv_frame(
            MSG_PUT_SLAB,
            auth_token=TEST_AUTH_TOKEN,
            seq_id=99,
            meta={"slab_id": "exp_0"},
            payload=payload,
            codec="lz4",
        )

        # Wrong auth token -> fail-closed ClusterVVRAMAuthError
        with self.assertRaises(ClusterVVRAMAuthError):
            decode_hlxv_frame(frame, auth_token="wrong-secret-token-99999")

        # 1-bit flip in wire payload -> fails HMAC before decompression
        tampered = bytearray(frame)
        tampered[-1] ^= 0x01
        with self.assertRaises(ClusterVVRAMAuthError):
            decode_hlxv_frame(tampered, auth_token=TEST_AUTH_TOKEN)

        # Invalid magic -> ClusterVVRAMProtocolError
        bad_magic = bytearray(frame)
        bad_magic[0:4] = b"NOPE"
        with self.assertRaises(ClusterVVRAMProtocolError):
            decode_hlxv_frame(bad_magic, auth_token=TEST_AUTH_TOKEN)

        # Forge valid HMAC over mismatched payload_raw_sha256 -> explicitly hits ClusterVVRAMIntegrityError!
        key = TEST_AUTH_TOKEN.encode("utf-8")
        meta_b = b'{"slab_id":"tampered"}'
        meta_sha = hashlib.sha256(meta_b).digest()
        wrong_pay_sha = hashlib.sha256(b"different-bytes").digest()
        prefix = _HLXV_HEADER_PREFIX_STRUCT.pack(
            HLXV_MAGIC,
            1,
            MSG_PUT_SLAB,
            CODEC_RAW,
            FLAG_AUTH_HMAC,
            1,
            len(meta_b),
            len(payload),
            len(payload),
            int(time.time() * 1e6),
            meta_sha,
            wrong_pay_sha,
        )
        mac = hmac.new(key, prefix, hashlib.sha256)
        mac.update(meta_b)
        mac.update(payload)
        forged_frame = prefix + mac.digest() + meta_b + payload
        with self.assertRaises(ClusterVVRAMIntegrityError):
            decode_hlxv_frame(forged_frame, auth_token=TEST_AUTH_TOKEN)

        # Also check mismatched meta_sha256 with valid HMAC -> ClusterVVRAMIntegrityError!
        wrong_meta_sha = hashlib.sha256(b"{}").digest()
        good_pay_sha = hashlib.sha256(payload).digest()
        prefix2 = _HLXV_HEADER_PREFIX_STRUCT.pack(
            HLXV_MAGIC,
            1,
            MSG_PUT_SLAB,
            CODEC_RAW,
            FLAG_AUTH_HMAC,
            2,
            len(meta_b),
            len(payload),
            len(payload),
            int(time.time() * 1e6),
            wrong_meta_sha,
            good_pay_sha,
        )
        mac2 = hmac.new(key, prefix2, hashlib.sha256)
        mac2.update(meta_b)
        mac2.update(payload)
        forged_meta_frame = prefix2 + mac2.digest() + meta_b + payload
        with self.assertRaises(ClusterVVRAMIntegrityError):
            decode_hlxv_frame(forged_meta_frame, auth_token=TEST_AUTH_TOKEN)


# =============================================================================
# 3. Daytime-Safe Token-Bucket Bandwidth Limiter
# =============================================================================
class DaytimeBandwidthCapTests(unittest.TestCase):
    def test_deterministic_daytime_vs_nighttime_schedule(self) -> None:
        fake_now = [100.0]
        slept: list[float] = []
        hour = [14]  # 2:00 PM -> daytime

        def _clock() -> float:
            return fake_now[0]

        def _sleep(dt: float) -> None:
            slept.append(dt)
            fake_now[0] += dt

        bucket = DaytimeSafeTokenBucket(
            daytime_cap_mbps=200.0,
            nighttime_cap_mbps=800.0,
            daytime_hours=(7, 23),
            burst_bytes=16384,
            clock_fn=_clock,
            sleep_fn=_sleep,
            hour_fn=lambda: hour[0],
        )
        self.assertTrue(bucket.is_daytime())
        self.assertAlmostEqual(bucket.active_cap_mbps, 200.0, places=2)

        # Send 250 KB (2 Mbits) at 200 Mbps -> ~0.01s minus initial 16 KiB burst
        s_day = bucket.consume(250_000)
        self.assertGreater(s_day, 0.008)
        self.assertLess(s_day, 0.012)

        # Switch to 2:00 AM -> nighttime cap unlocks 4x faster rate
        hour[0] = 2
        self.assertFalse(bucket.is_daytime())
        self.assertAlmostEqual(bucket.active_cap_mbps, 800.0, places=2)
        s_night = bucket.consume(250_000)
        self.assertGreater(s_night, 0.002)
        self.assertLess(s_night, 0.0035)
        self.assertGreater(s_day / s_night, 3.0)

    def test_real_loopback_bandwidth_cap_compliance(self) -> None:
        # Cap outbound server stream to 40 Mbps (~5 MB/s) and fetch 1.25 MiB (~10 Mbits) -> >= 0.20s!
        cap_mbps = 40.0
        payload = bytes((i * 37) & 0xFF for i in range(1_250_000))  # 1.25 MB = 10 Mbits
        srv_limiter = DaytimeSafeTokenBucket(override_cap_mbps=cap_mbps, burst_bytes=32_768)
        with ClusterVVRAMNodeServer(
            auth_token=TEST_AUTH_TOKEN,
            host="127.0.0.1",
            port=0,
            default_codec="raw",
            bandwidth_limiter=srv_limiter,
        ) as srv:
            srv.put_object("slab", "bw_test_slab", payload, {"quant_format": "raw_bf16"})
            with ClusterVVRAMClient(
                host="127.0.0.1",
                port=srv.port,
                auth_token=TEST_AUTH_TOKEN,
                default_codec="raw",
                use_pinned_uva=False,
            ) as cli:
                t0 = time.perf_counter()
                res = cli.get_slab("bw_test_slab", codec="raw", use_local_cache=False)
                elapsed_s = time.perf_counter() - t0
                self.assertTrue(res.found)
                self.assertEqual(res.payload, payload)
                measured_mbps = (len(payload) * 8.0) / (elapsed_s * 1_000_000.0)
                # Allow small burst window (~32 KiB) headroom over 40 Mbps cap
                self.assertLessEqual(measured_mbps, cap_mbps * 1.20)
                self.assertGreater(srv_limiter.total_throttle_events, 0)
                self.assertGreater(srv_limiter.total_sleep_s, 0.15)


# =============================================================================
# 4. Optimal Dual-Machine Split-Execution Planner + HLX v5 Integration
# =============================================================================
class DualBlackwellPlannerTests(unittest.TestCase):
    def test_plan_qwen4_mode1_default_and_hlx_v5_calibration(self) -> None:
        from qwen_learning.hlx_v5_self_evolving_compiler import SelfEvolvingSiliconCostModel

        cm = SelfEvolvingSiliconCostModel()
        smp = cm.build_features(
            ARCH_RTX5090,
            op="fused_fp8_dequant_gemv",
            bytes_io=1024 * 1024,
            tier="gmem",
            pdl_enable=True,
            flops=2.0 * 1024 * 1024,
        )
        cm.update(smp, measured_us=12.5)

        plan = plan_dual_blackwell_execution(
            "qwen4_35b_a3b",
            prompt_tokens=8_192,
            lan_link_gbps=2.5,
            daytime_cap_mbps=350.0,
            hlx_v5_cost_model=cm,
        )
        self.assertEqual(plan["version"], VERSION)
        self.assertAlmostEqual(plan["cluster_pool"]["combined_usable_virtual_vram_tib"], 4.22, places=2)
        self.assertEqual(plan["hlx_v5_cost_calibration"][ARCH_RTX5090]["updates_count"], 1)
        self.assertIn("wave45f_uva_reference", plan["cluster_pool"])
        self.assertEqual(plan["recommended_mode"], MODE_INDEPENDENT_PORTS)

        m1 = plan["modes"][MODE_INDEPENDENT_PORTS]
        self.assertEqual(m1["pc_endpoint"]["ui_port"], 8094)
        self.assertEqual(m1["pc_endpoint"]["engine_port"], 8000)
        self.assertEqual(m1["pc_endpoint"]["profile_tag"], "rtx5090-max-speed")
        self.assertEqual(m1["spark_endpoint"]["ui_port"], 8095)
        self.assertEqual(m1["spark_endpoint"]["engine_port"], 8001)
        self.assertEqual(m1["spark_endpoint"]["profile_tag"], "spark-gb10-max-speed")
        self.assertTrue(m1["zero_lan_decode_stall"])
        self.assertGreater(m1["aggregate_cluster_decode_tok_s"], m1["pc_endpoint"]["predicted_decode_tok_s"])

    def test_mode2_kv_transfer_vs_recompute_breakeven_physics(self) -> None:
        from qwen_learning.blackwell_cluster_vvram_fabric import CANONICAL_DUAL_BLACKWELL_WORKLOADS

        spec = CANONICAL_DUAL_BLACKWELL_WORKLOADS["qwen4_35b_a3b"]
        # Tiny prompt on slow link -> local recompute wins
        small_slow = compute_kv_transfer_vs_recompute(
            spec, prompt_tokens=256, node=NODE_RTX5090_PC, lan_effective_mbps=100.0
        )
        self.assertFalse(small_slow["transfer_beats_recompute"])

        # Long context (131K) on 10 GbE -> compressed KV transfer cleanly beats quadratic recompute!
        long_fast = compute_kv_transfer_vs_recompute(
            spec, prompt_tokens=131_072, node=NODE_RTX5090_PC, lan_effective_mbps=8_800.0
        )
        self.assertTrue(long_fast["transfer_beats_recompute"])
        self.assertGreater(long_fast["speedup_vs_recompute_x"], 1.5)
        self.assertIsNotNone(long_fast["breakeven_tokens_at_current_lan"])
        self.assertIsNotNone(long_fast["breakeven_lan_mbps"])

        # Planner recommends Mode 2 for long context over fast LAN
        plan_long = plan_dual_blackwell_execution(
            "qwen4_35b_a3b",
            prompt_tokens=131_072,
            lan_link_gbps=10.0,
        )
        self.assertEqual(plan_long["recommended_mode"], MODE_DISAGGREGATED_PREFILL_KV)

    def test_mode3_giant_1t_kimi_cooperative_vs_standalone_spark(self) -> None:
        plan_1g = plan_dual_blackwell_execution(
            "kimi_k3_1_pro_1t_a32b",
            prompt_tokens=32_768,
            lan_link_gbps=1.0,
        )
        self.assertEqual(plan_1g["recommended_mode"], MODE_GIANT_1T_COOPERATIVE)
        m3 = plan_1g["modes"][MODE_GIANT_1T_COOPERATIVE]
        self.assertTrue(m3["feasible"])
        t3a = m3["option_3a_5090_hot_plus_spark_tier4_expert_vault"]["predicted_decode_tok_s"]
        t3b = m3["option_3b_compact_activation_pipeline_split"]["predicted_decode_tok_s"]
        t3c = m3["option_3c_standalone_spark_4tier_nvme"]["predicted_decode_tok_s"]
        # Honest physics on 1 GbE: Activation Pipeline Split (~7 KiB/step) and Standalone Spark NVMe
        # massively beat pulling 1.15 MiB cold experts over 1 GbE!
        self.assertGreater(t3b, t3a)
        self.assertGreater(t3c, t3a)
        self.assertIn(
            m3["recommended_giant_strategy"],
            ("cooperative_activation_pipeline_split", "standalone_spark_4tier_nvme"),
        )


# =============================================================================
# 5. Real Loopback Server <-> Client End-to-End Tests (CPU)
# =============================================================================
class LoopbackClusterFabricCPUTests(unittest.TestCase):
    def test_full_loopback_slabs_kv_speedpack_nvme_spill_prefetch_and_cost_sync(self) -> None:
        from qwen_learning.hlx_v5_self_evolving_compiler import (
            SelfEvolvingSiliconCostModel,
            sign_silicon_cost_table,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Tiny 96 KiB server RAM forces real Wave 46A `.hlx_vram` NVMe spillover!
            with ClusterVVRAMNodeServer(
                auth_token=TEST_AUTH_TOKEN,
                host="127.0.0.1",
                port=0,
                node_spec=NODE_DGX_SPARK_GB10,
                max_ram_bytes=96 * 1024,
                nvme_dir=Path(tmpdir) / "spark_nvme",
                default_codec="lz4",
            ) as srv:
                with BlackwellClusterVirtualVRAMFabric(
                    auth_token=TEST_AUTH_TOKEN,
                    local_node=NODE_RTX5090_PC,
                    peer_node=NODE_DGX_SPARK_GB10,
                    peer_host="127.0.0.1",
                    peer_port=srv.port,
                    local_uva_cache_bytes=16 * 1024 * 1024,
                    use_pinned_uva=False,
                    default_codec="lz4",
                    override_cap_mbps=0.0,
                ) as fab:
                    assert fab.client is not None
                    pong = fab.client.ping()
                    self.assertTrue(pong["ok"])
                    self.assertEqual(pong["node_id"], NODE_DGX_SPARK_GB10.node_id)

                    # Store 4 x 48 KiB slabs -> forces 2+ spills to Wave 46A `.hlx_vram` NVMe!
                    slabs: dict[str, bytes] = {}
                    for i in range(4):
                        sid = f"kimi_L{i}_E{i * 3}"
                        raw = (f"LUT2-EXPERT-{i}-".encode() * 3072)[: 48 * 1024]
                        slabs[sid] = raw
                        ack = fab.store_slab(sid, raw, meta={"quant_format": "lut2_packed"}, codec="lz4")
                        self.assertTrue(ack["ok"])
                    self.assertGreaterEqual(srv.nvme_spills, 2)

                    # Async batched prefetch pulls ALL 4 slabs (both peer_ram & peer_nvme!) bit-exact!
                    pf = fab.prefetch_slabs_async(list(slabs.keys()), codec="lz4").result(timeout=10.0)
                    self.assertEqual(pf["prefetched"], 4)
                    self.assertFalse(pf["offline"])

                    # Subsequent reads hit local UVA cache with 0 wire bytes & 0.0 diff!
                    for sid, orig in slabs.items():
                        res = fab.fetch_slab(sid)
                        self.assertTrue(res.found)
                        self.assertEqual(res.source, "local_uva_cache")
                        self.assertEqual(res.wire_bytes, 0)
                        self.assertEqual(res.payload, orig)

                    # Direct uncached fetch of spilled NVMe slab verifies peer_nvme tier bit-exact!
                    res_nvme = fab.client.get_slab("kimi_L0_E0", use_local_cache=False, populate_local_cache=False)
                    self.assertTrue(res_nvme.found)
                    self.assertEqual(res_nvme.source, "peer_nvme")
                    self.assertEqual(res_nvme.payload, slabs["kimi_L0_E0"])

                    # Shared KV prefix-cache page roundtrip
                    kv_bytes = bytes((i * 13) & 0xFF for i in range(32 * 1024))
                    fab.store_kv_page("sys_prompt_sha_L0_P0", kv_bytes, meta={"tokens": 256}, codec="lz4")
                    kv_res = fab.fetch_kv_page("sys_prompt_sha_L0_P0", codec="lz4")
                    self.assertTrue(kv_res.found)
                    self.assertEqual(kv_res.payload, kv_bytes)

                    # Shared SpeedPack artifact roundtrip
                    sp_bytes = b"HLX-SPEEDPACK-LUT2-HEADER-" + (b"\x5A\xA5\x0F\xF0" * 4096)
                    fab.client.put_speedpack("qwen4_speedpack_v1", sp_bytes, meta={"layers": 40})
                    sp_res = fab.client.get_speedpack("qwen4_speedpack_v1")
                    self.assertTrue(sp_res.found)
                    self.assertEqual(sp_res.payload, sp_bytes)

                    # Bidirectional signed HLX v5 silicon cost table sync
                    cm = SelfEvolvingSiliconCostModel()
                    smp = cm.build_features(
                        ARCH_RTX5090,
                        op="fused_fp8_dequant_gemv",
                        bytes_io=65536,
                        tier="uva_pinned",
                        flops=131072.0,
                    )
                    cm.update(smp, measured_us=4.2)
                    fab._hlx_v5_cost_model = cm
                    push_ack = fab.sync_hlx_v5_cost_model(ARCH_RTX5090)
                    self.assertTrue(push_ack["ok"])
                    self.assertEqual(push_ack["updates_count"], 1)

                    pull_ack = fab.pull_hlx_v5_cost_model(ARCH_RTX5090)
                    self.assertTrue(pull_ack["ok"])
                    self.assertEqual(pull_ack["updates_count"], 1)

                    # Catalog lists all stored items
                    cat = fab.client.list_catalog()
                    self.assertEqual(len(cat["slabs"]), 4)
                    self.assertIn("sys_prompt_sha_L0_P0", cat["kv_pages"])
                    self.assertIn("qwen4_speedpack_v1", cat["speedpacks"])
                    self.assertIn(ARCH_RTX5090, cat["hlx_v5_cost_tables"])

                    # Telemetry is cleanly JSON-serializable
                    tel = fab.telemetry()
                    json.dumps(tel)
                    self.assertEqual(tel["iq_loss_pct"], 0.0)
                    self.assertAlmostEqual(tel["combined_usable_virtual_vram_tib"], 4.22, places=2)

                    # Reject tampered HLX v5 cost table push on server!
                    bad_env = sign_silicon_cost_table(cm.get_state(ARCH_DGX_SPARK).to_payload())
                    bad_env["payload"]["updates_count"] = 99999
                    with self.assertRaises(Exception):
                        fab.client.push_hlx_v5_cost_table(bad_env)

    def test_auth_rejection_wire_tamper_and_graceful_offline_fallback(self) -> None:
        with ClusterVVRAMNodeServer(
            auth_token=TEST_AUTH_TOKEN,
            host="127.0.0.1",
            port=0,
        ) as srv:
            srv.put_object("slab", "hot_slab", b"exact-weights-12345" * 100)
            srv.put_object("slab", "cold_slab", b"cold-weights-67890" * 100)

            # 1. Wrong auth token rejected fail-closed
            with ClusterVVRAMClient(
                host="127.0.0.1",
                port=srv.port,
                auth_token="invalid-attacker-token-000",
                use_pinned_uva=False,
            ) as bad_cli:
                with self.assertRaises(ClusterVVRAMAuthError):
                    bad_cli.ping()
                self.assertGreaterEqual(bad_cli.auth_rejections, 1)

            # 2. Live wire byte flip rejected fail-closed by authenticated client
            with ClusterVVRAMClient(
                host="127.0.0.1",
                port=srv.port,
                auth_token=TEST_AUTH_TOKEN,
                use_pinned_uva=False,
                circuit_breaker_failures=1,
                circuit_breaker_cooldown_s=2.0,
            ) as cli:
                # Warm local UVA cache with `hot_slab`
                r_hot = cli.get_slab("hot_slab")
                self.assertTrue(r_hot.found)
                self.assertEqual(r_hot.source, "peer_ram")

                # Inject 1-bit wire tamper on next server response -> client rejects fail-closed!
                srv._tamper_next_response_byte = True
                with self.assertRaises((ClusterVVRAMAuthError, ClusterVVRAMIntegrityError)):
                    cli.get_slab("cold_slab", use_local_cache=False)

                # Stop peer server -> simulate Spark going offline!
                srv.stop()

                # Cached `hot_slab` still serves seamlessly at 0 ms from local cache!
                r_cached = cli.get_slab("hot_slab")
                self.assertTrue(r_cached.found)
                self.assertEqual(r_cached.source, "local_uva_cache")

                # Uncached `cold_slab` falls back gracefully to local callback without crashing!
                r_fb = cli.get_slab(
                    "cold_slab",
                    use_local_cache=False,
                    graceful_fallback=True,
                    fallback_fn=lambda sid: (b"local-nvme-fallback", {"slab_id": sid}),
                )
                self.assertTrue(r_fb.found)
                self.assertTrue(r_fb.fallback_used)
                self.assertEqual(r_fb.source, "local_fallback")
                self.assertEqual(r_fb.payload, b"local-nvme-fallback")

                # Without fallback callback, returns clean structured `offline_miss` (never hangs!)
                r_miss = cli.get_slab("missing_when_offline", graceful_fallback=True)
                self.assertFalse(r_miss.found)
                self.assertTrue(r_miss.fallback_used)
                self.assertEqual(r_miss.source, "offline_miss")
                self.assertGreaterEqual(cli.graceful_fallbacks, 2)

    def test_attach_to_qwen4_runtime_and_cpu_loopback_benchmark(self) -> None:
        from qwen_learning.hlx_v5_self_evolving_compiler import HLXv5SelfEvolvingCompiler

        fake_rt = types.SimpleNamespace(device="cpu")
        comp = HLXv5SelfEvolvingCompiler(auto_detect=False)
        fake_rt._hlx_v5_compiler = comp

        info = attach_to_qwen4_runtime(fake_rt, auth_token=TEST_AUTH_TOKEN)
        self.assertTrue(info["attached"])
        self.assertTrue(info["hlx_v5_cost_model_linked"])
        self.assertTrue(hasattr(fake_rt, "cluster_vvram_telemetry"))
        self.assertTrue(hasattr(fake_rt, "prefetch_cluster_slabs_async"))
        tel = fake_rt.cluster_vvram_telemetry()
        self.assertEqual(tel["iq_loss_pct"], 0.0)
        fab = fake_rt._blackwell_cluster_vvram_fabric
        fab.detach_from_qwen4_runtime(fake_rt)
        self.assertIsNone(fake_rt._blackwell_cluster_vvram_fabric)
        fab.close()
        comp.close()

        # Run CPU loopback tensor benchmark (0.0 bit-exact diff!)
        bench = run_cluster_vvram_loopback_benchmark(
            auth_token=TEST_AUTH_TOKEN,
            num_slabs=4,
            slab_shape=(128, 128),
            kv_tokens=256,
            codec="lz4",
            use_cuda=False,
        )
        self.assertFalse(bench["cuda_live"])
        self.assertEqual(bench["max_slab_abs_diff"], 0.0)
        self.assertEqual(bench["slab_bit_exact_count"], 4)
        self.assertEqual(bench["kv_max_abs_diff"], 0.0)
        self.assertTrue(bench["kv_bit_exact"])
        self.assertEqual(bench["peak_gpu_vram_mib"], 0.0)

    def test_local_uva_cache_lru_eviction_budget_and_remote_not_found(self) -> None:
        cache = LocalPinnedUVASlabCache(max_cache_bytes=1024, use_pinned_uva=False)
        cache.put("a", b"A" * 512)
        cache.put("b", b"B" * 512)
        self.assertEqual(cache.telemetry()["used_bytes"], 1024)
        # Touch 'a' so 'b' becomes LRU
        self.assertIsNotNone(cache.get("a"))
        cache.put("c", b"C" * 512)
        self.assertTrue(cache.contains("a"))
        self.assertFalse(cache.contains("b"))
        self.assertTrue(cache.contains("c"))
        self.assertEqual(cache.telemetry()["evictions"], 1)
        with self.assertRaises(ClusterVVRAMBudgetError):
            cache.put("too_big", b"X" * 2048)

        with ClusterVVRAMNodeServer(auth_token=TEST_AUTH_TOKEN, host="127.0.0.1", port=0) as srv:
            srv.put_object("slab", "present_one", b"DATA" * 256)
            with ClusterVVRAMClient(
                host="127.0.0.1",
                port=srv.port,
                auth_token=TEST_AUTH_TOKEN,
                use_pinned_uva=False,
            ) as cli:
                with self.assertRaises(ClusterVVRAMNotFoundError):
                    cli.get_slab("definitely_missing_slab")
                batch = cli.batch_get_slabs(["present_one", "missing_one"])
                self.assertTrue(batch["present_one"].found)
                self.assertFalse(batch["missing_one"].found)
                self.assertEqual(batch["missing_one"].source, "peer_miss")

                # Verify raw, lz4, and zstd/zlib codecs all roundtrip bit-exact over live TCP
                for c in ("raw", "lz4", "zstd", "zlib"):
                    p = (f"codec-{c}-" * 512).encode("utf-8")
                    cli.put_slab(f"s_{c}", p, codec=c)
                    r = cli.get_slab(f"s_{c}", codec=c, use_local_cache=False)
                    self.assertTrue(r.found)
                    self.assertEqual(r.payload, p)


# =============================================================================
# 6. Live RTX 5090 CUDA Proof (< 256 MiB Peak VRAM, :8000 Untouched!)
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live Blackwell CUDA GPU required")
class LiveRTX5090ClusterVVRAMTests(unittest.TestCase):
    def test_live_rtx5090_loopback_pinned_uva_to_gpu_bit_exact_under_256mib(self) -> None:
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 1. End-to-end loopback benchmark: Server -> HLXV TCP -> Dual SHA-256 -> Pinned UVA -> RTX 5090 GPU!
        bench = run_cluster_vvram_loopback_benchmark(
            auth_token=TEST_AUTH_TOKEN,
            num_slabs=8,
            slab_shape=(512, 512),  # 8 * 512 KiB = 4 MiB BF16 slabs + 512 KiB KV page
            kv_tokens=1024,
            codec="lz4",
            use_cuda=True,
        )
        self.assertTrue(bench["cuda_live"])
        self.assertEqual(bench["max_slab_abs_diff"], 0.0)
        self.assertEqual(bench["slab_bit_exact_count"], 8)
        self.assertEqual(bench["kv_max_abs_diff"], 0.0)
        self.assertTrue(bench["kv_bit_exact"])
        self.assertTrue(bench["under_256mib_vram_cap"])
        self.assertLess(bench["peak_gpu_vram_mib"], 256.0)
        uva_tel = bench["client_telemetry"]["local_pinned_uva_cache"]
        self.assertEqual(uva_tel["gpu_vram_bytes"], 0)
        self.assertGreaterEqual(uva_tel["pinned_uva_entries"], 8)

        # 2. Direct FP8-E4M3fn / LUT2 packed uint8 + BF16 GPU roundtrip verification (`0.0` diff!)
        with ClusterVVRAMNodeServer(
            auth_token=TEST_AUTH_TOKEN,
            host="127.0.0.1",
            port=0,
            node_spec=NODE_DGX_SPARK_GB10,
            max_ram_bytes=64 * 1024 * 1024,
            default_codec="auto",
        ) as srv:
            with BlackwellClusterVirtualVRAMFabric(
                auth_token=TEST_AUTH_TOKEN,
                local_node=NODE_RTX5090_PC,
                peer_node=NODE_DGX_SPARK_GB10,
                peer_host="127.0.0.1",
                peer_port=srv.port,
                local_uva_cache_bytes=64 * 1024 * 1024,
                use_pinned_uva=True,
                default_codec="auto",
                override_cap_mbps=0.0,
            ) as fab:
                gen = torch.Generator(device="cpu").manual_seed(2026)
                lut2_u8 = torch.randint(0, 256, (1024, 512), generator=gen, dtype=torch.uint8)
                bf16_kv = torch.randn((4, 512, 128), generator=gen, dtype=torch.bfloat16)

                from qwen_learning.blackwell_elastic_vram_uva_engine import quantize_fp8_e4m3fn_np

                w_f32 = torch.randn((512, 512), generator=gen, dtype=torch.float32).numpy()
                fp8_q_np, fp8_sc_np = quantize_fp8_e4m3fn_np(w_f32)
                fp8_q_t = torch.from_numpy(fp8_q_np)
                fp8_sc_t = torch.from_numpy(fp8_sc_np)

                fab.store_tensor_slab("lut2_cold_expert_L7_E19", lut2_u8, quant_format="lut2_packed")
                fab.store_tensor_slab("fp8_warm_expert_L2_E04", fp8_q_t, quant_format="fp8_e4m3fn")
                fab.store_tensor_slab("fp8_warm_expert_L2_E04_sc", fp8_sc_t, quant_format="raw_bf16")
                fab.store_tensor_slab("kv_prefix_L3_P1", bf16_kv, quant_format="raw_bf16")

                gpu_lut2, r1 = fab.fetch_tensor_to_device("lut2_cold_expert_L7_E19", device="cuda:0")
                gpu_fp8, r_fp8 = fab.fetch_tensor_to_device("fp8_warm_expert_L2_E04", device="cuda:0")
                gpu_sc, r_sc = fab.fetch_tensor_to_device("fp8_warm_expert_L2_E04_sc", device="cuda:0")
                gpu_kv, r2 = fab.fetch_tensor_to_device("kv_prefix_L3_P1", device="cuda:0")
                torch.cuda.synchronize()

                self.assertTrue(r1.found and r_fp8.found and r_sc.found and r2.found)
                self.assertIsNotNone(gpu_lut2)
                self.assertIsNotNone(gpu_fp8)
                self.assertIsNotNone(gpu_sc)
                self.assertIsNotNone(gpu_kv)
                self.assertTrue(gpu_lut2.is_cuda and gpu_fp8.is_cuda and gpu_sc.is_cuda and gpu_kv.is_cuda)
                self.assertTrue(torch.equal(gpu_lut2.cpu(), lut2_u8))
                self.assertTrue(torch.equal(gpu_fp8.cpu(), fp8_q_t))
                self.assertTrue(torch.equal(gpu_sc.cpu(), fp8_sc_t))
                self.assertTrue(torch.equal(gpu_kv.cpu().view(torch.uint16), bf16_kv.view(torch.uint16)))
                self.assertEqual(
                    float((gpu_kv.cpu().float() - bf16_kv.float()).abs().max().item()),
                    0.0,
                )

                # Confirm local Pinned UVA cache mapped real 64-bit GPU UVA pointers (`0 B` GPU VRAM!)
                self.assertEqual(fab.local_cache.telemetry()["gpu_vram_bytes"], 0)
                self.assertGreaterEqual(fab.local_cache.telemetry()["pinned_uva_entries"], 4)

                del gpu_lut2, gpu_fp8, gpu_sc, gpu_kv

        peak_bytes = int(torch.cuda.max_memory_allocated())
        self.assertLess(peak_bytes, MAX_GPU_BENCH_VRAM_BYTES)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
