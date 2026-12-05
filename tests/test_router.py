import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from qwen_learning.router import (RouterError, analyze_routing_probe,
                                  inspect_base, read_gguf_header,
                                  stage_router_candidate, validate_candidate)


def make_base(path, arch="qwen4exp", *, dims=(4, 3), used=2, shard=None, tensor=True,
              minimal=False, total=None, tensor_name='blk.0.ffn_gate_inp.weight'):
    def string(s):
        s = s.encode()
        return struct.pack("<Q", len(s)) + s
    md = [("general.architecture", 8, arch), (arch + ".embedding_length", 4, dims[0]),
          (arch + ".expert_count", 4, dims[1]), (arch + ".expert_used_count", 4, used)]
    if minimal:
        md = []
    if total is not None:
        md += [("split.tensors.count", 4, total)]
    if shard is not None:
        md += [("split.count", 4, 2), ("split.no", 4, shard)]
    data = bytearray(b"GGUF" + struct.pack("<IQQ", 3, int(tensor), len(md)))
    for key, typ, value in md:
        data += string(key) + struct.pack("<I", typ)
        data += string(value) if typ == 8 else struct.pack("<I", value)
    if tensor:
        data += string(tensor_name) + struct.pack("<IQQIQ", 2, *dims, 0, 0)
    data += b"\0" * (-len(data) % 32)
    data += b"\0" * (math.prod(dims) * 4 if tensor else 1)
    path.write_bytes(data)


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / "base.gguf"
        make_base(self.base)

    def test_real_binary_contract_and_unchanged_source(self):
        old = self.base.read_bytes()
        manifest = stage_router_candidate(self.base, self.root / "candidates", feature_vector=[1, 0, 0, 0], expert_direction=[1, 0, -1])
        output = Path(manifest["adapter_path"])
        header = read_gguf_header(output)
        self.assertEqual(header["metadata"]["general.type"], "adapter")
        self.assertEqual(header["metadata"]["adapter.type"], "lora")
        self.assertEqual(header["metadata_types"]["adapter.lora.alpha"], 6)
        a = header["tensors"]["blk.0.ffn_gate_inp.weight.lora_a"]
        b = header["tensors"]["blk.0.ffn_gate_inp.weight.lora_b"]
        self.assertEqual(a["dimensions"], [4, 1])
        self.assertEqual(b["dimensions"], [1, 3])
        raw = output.read_bytes()
        av = struct.unpack_from("<4f", raw, header["data_offset"] + a["offset"])
        bv = struct.unpack_from("<3f", raw, header["data_offset"] + b["offset"])
        self.assertEqual(av, (1, 0, 0, 0))
        self.assertGreater(bv[0], 0)
        self.assertLess(bv[2], 0)
        self.assertLessEqual(math.sqrt(sum(x*x for x in av) * sum(x*x for x in bv)), .01)
        self.assertEqual(old, self.base.read_bytes())
        self.assertEqual(manifest["adapter_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(json.loads(Path(manifest["manifest_path"]).read_text())["status"], "candidate_only")

    def test_reproducible_content_separate_staging(self):
        one = stage_router_candidate(self.base, self.root, seed=19)
        two = stage_router_candidate(self.base, self.root, seed=19)
        three = stage_router_candidate(self.base, self.root, seed=20)
        self.assertEqual(one["adapter_sha256"], two["adapter_sha256"])
        self.assertNotEqual(one["adapter_path"], two["adapter_path"])
        self.assertNotEqual(one["adapter_sha256"], three["adapter_sha256"])

    def test_validation_checks_bytes_not_manifest_claims(self):
        candidate = stage_router_candidate(self.base, self.root)
        result = validate_candidate(candidate["manifest_path"], scale=-.5)
        self.assertTrue(result["integrity_verified"])
        self.assertFalse(result["activation_approved"])
        self.assertAlmostEqual(result["effective_delta_frobenius_norm"], .005, places=7)
        for scale in (2, True, float("nan")):
            with self.assertRaises(RouterError):
                validate_candidate(candidate["manifest_path"], scale=scale)
        adapter = Path(candidate["adapter_path"])
        adapter.write_bytes(adapter.read_bytes()[:-1] + b"\x01")
        with self.assertRaisesRegex(RouterError, "hash mismatch"):
            validate_candidate(candidate["manifest_path"])

    def test_validation_rejects_unsafe_factor_even_with_updated_hash(self):
        candidate = stage_router_candidate(self.base, self.root)
        adapter = Path(candidate["adapter_path"])
        raw = bytearray(adapter.read_bytes())
        header = read_gguf_header(adapter)
        struct.pack_into("<f", raw, header["data_offset"], 1000.)
        adapter.write_bytes(raw)
        candidate["adapter_sha256"] = hashlib.sha256(raw).hexdigest()
        Path(candidate["manifest_path"]).write_text(json.dumps(candidate))
        with self.assertRaisesRegex(RouterError, "norm bound"):
            validate_candidate(candidate["manifest_path"])

    def test_wrong_family_missing_router_and_bad_bounds(self):
        for args in ({"step_norm": .2}, {"step_norm": float("nan")}, {"step_norm": True},
                     {"step_norm": 1e-300}, {"feature_vector": [0]*4},
                     {"expert_direction": [1, float("nan"), 0]}, {"layer": True}):
            with self.subTest(args=args), self.assertRaises(RouterError):
                stage_router_candidate(self.base, self.root, **args)
        make_base(self.base, arch="qwen2")
        with self.assertRaises(RouterError):
            inspect_base(self.base)
        make_base(self.base, tensor=False)
        with self.assertRaises(RouterError):
            inspect_base(self.base)

    def test_shard_completeness(self):
        make_base(self.base, shard=0)
        other = self.root / "second.gguf"
        make_base(other, shard=1, tensor=False)
        with self.assertRaisesRegex(RouterError, "every shard"):
            inspect_base(self.base)
        self.assertEqual(inspect_base([self.base, other])["dimensions"], [4, 3])
        with self.assertRaises(RouterError):
            inspect_base([self.base, self.base])

    def test_realistic_minimal_shard_can_hold_router_and_be_supplied_first(self):
        other = self.root / "second.gguf"
        make_base(self.base, shard=0, total=2, tensor_name="token_embd.weight")
        make_base(other, shard=1, total=2, minimal=True)
        report = inspect_base([other, self.base])
        self.assertEqual(report["architecture"], "qwen4exp")
        self.assertEqual(report["dimensions"], [4, 3])
        self.assertEqual(report["sources"][0]["path"], str(self.base))

    def test_split_conflicts_and_missing_metadata_are_rejected(self):
        other = self.root / "second.gguf"
        make_base(self.base, shard=0, total=2)
        for opts in (dict(shard=1, total=3, minimal=True),
                     dict(shard=1, total=2, arch="qwen2"),
                     dict(shard=1, total=2, dims=(5,3), tensor_name="token_embd.weight"),
                     dict(shard=1, total=2, minimal=True),
                     dict(tensor_name="token_embd.weight")):
            with self.subTest(opts=opts), self.assertRaises(RouterError):
                make_base(other, **opts)
                inspect_base([self.base, other])

    def test_truncated_and_malicious_header(self):
        self.base.write_bytes(self.base.read_bytes()[:-1])
        with self.assertRaises(RouterError):
            read_gguf_header(self.base)
        self.base.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 2**63))
        with self.assertRaises(RouterError):
            read_gguf_header(self.base)

    def test_probe_membership_and_mixture_are_separate(self):
        before = {"token_ids": [1, 2], "experts": [[0, 1], [1, 2]], "weights": [[.2, .8], [.3, .7]]}
        on = {"token_ids": [1, 2], "experts": [[1, 0], [0, 2]], "weights": [[.7, .3], [.3, .7]]}
        after = {"token_ids": [1, 2], "experts": [[1, 0], [2, 1]], "weights": [[.8, .2], [.7, .3]]}
        result = analyze_routing_probe(before, on, after, 2)
        self.assertEqual(result["membership_changed_tokens"], 1)
        self.assertEqual(result["mixture_changed_tokens"], 2)
        self.assertTrue(result["probe_passed"])
        self.assertEqual(result["quality_improvement"], "not_measured")
        after["weights"][0] = [.7, .3]
        self.assertFalse(analyze_routing_probe(before, on, after, 2)["probe_passed"])

    def test_probe_rejects_changed_tokens_and_expert_count(self):
        run = {"token_ids": [1], "experts": [[0, 1]]}
        with self.assertRaises(RouterError):
            analyze_routing_probe(run, {"token_ids": [2], "experts": [[0, 1]]}, run, 2)
        with self.assertRaises(RouterError):
            analyze_routing_probe(run, {"token_ids": [1], "experts": [[0]]}, run, 2)
        self.assertIsNone(analyze_routing_probe(run, run, run, 2)["mixture_restored"])

    def test_no_effect_and_order_only_cannot_pass_attachment(self):
        run = {"token_ids": [1], "experts": [[0, 1]], "weights": [[.2, .8]]}
        reordered = {"token_ids": [1], "experts": [[1, 0]], "weights": [[.8, .2]]}
        result = analyze_routing_probe(run, reordered, run, 2)
        self.assertFalse(result["probe_passed"])
        self.assertTrue(result["restoration_passed"])
        self.assertFalse(result["routing_effect_observed"])

    def test_mixture_only_effect_is_not_expert_membership_selection(self):
        run = {"token_ids": [1], "experts": [[0, 1]], "weights": [[.2, .8]]}
        changed = {"token_ids": [1], "experts": [[0, 1]], "weights": [[.3, .7]]}
        result = analyze_routing_probe(run, changed, run, 2)
        self.assertTrue(result["attachment_test_passed"])
        self.assertFalse(result["expert_selection_test_passed"])

    def test_bad_mixture_partial_evidence_and_ids_are_rejected(self):
        run = {"token_ids": [1], "experts": [[0, 1]], "weights": [[.2, .8]]}
        invalids = [{"token_ids": [1], "experts": [[0, 1]]},
                    {"token_ids": [1], "experts": [[0, 1]], "weights": [[float("nan"), .8]]},
                    {"token_ids": [1], "experts": [[0, 1]], "weights": [[True, .8]]},
                    {"token_ids": [1], "experts": [[0, 2]], "weights": [[.2, .8]]},
                    {"token_ids": [1], "experts": [[0, 0]], "weights": [[.2, .8]]}]
        for invalid in invalids:
            with self.subTest(invalid=invalid), self.assertRaises(RouterError):
                analyze_routing_probe(run, invalid, run, 2, total_experts=2)


if __name__ == "__main__":
    unittest.main()
