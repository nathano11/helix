"""The learnable memory policy: default ranking preserved, confirmed-pick
ground truth, and the strict-improvement verified gate."""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning.memory import MemoryStore


def _store(tmp):
    return MemoryStore(Path(tmp) / "memory.sqlite3", max_rows=200)


def _pick_line(tmp, winner, candidates):
    path = Path(tmp) / "memory-picks.jsonl"
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps({"query": "crafted", "candidates": candidates,
                                 "winner": winner, "at": 1}) + "\n")


class MemoryLearningTests(unittest.TestCase):
    def test_default_policy_reproduces_similarity_times_decay(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = _store(tmp)
            store.remember("brown fox jumps high", kind="note", context="a")
            store.remember("brown fox sleeps low", kind="note", context="a")
            result = store.search("brown fox", k=2)
            self.assertEqual(len(result), 2)
            for row in result:
                self.assertAlmostEqual(row["score"],
                                       row["similarity"] * row["decay"], places=12)
            self.assertEqual(store.search_policy(), {"overlap": 0.0, "recency": 0.0})

    def test_search_writes_context_and_confirm_pick_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = _store(tmp)
            store.remember("brown fox jumps", kind="note", context="a")
            store.remember("brown fox sleeping", kind="note", context="a")
            result = store.search("fox", k=2)
            context_path = Path(tmp) / "memory-search-context.json"
            self.assertTrue(context_path.is_file())
            context = json.loads(context_path.read_text(encoding="utf-8"))
            self.assertEqual([c["id"] for c in context["candidates"]],
                             [row["id"] for row in result])
            self.assertTrue(all(set(c) == {"id", "similarity", "decay", "overlap"}
                                for c in context["candidates"]))
            first = result[0]["id"]
            picked = store.confirm_pick(first)
            self.assertTrue(picked["picked"])
            self.assertEqual(picked["total_picks"], 1)
            second = store.confirm_pick(result[1]["id"])
            self.assertEqual(second["total_picks"], 2)
            import hashlib
            bogus = hashlib.sha256(b"bogus").hexdigest()[:32]
            with self.assertRaises(ValueError):
                store.confirm_pick("not-hex")
            bad = store.confirm_pick(bogus)
            self.assertFalse(bad["picked"])
            self.assertIn("candidates", bad["reason"])

    def test_picks_cap_at_128(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = _store(tmp)
            store.remember("apple banana", kind="note", context="a")
            store.remember("cherry date", kind="note", context="a")
            for _ in range(130):
                result = store.search("apple", k=2)
                store.confirm_pick(result[0]["id"])
            self.assertEqual(len(store._load_picks()), 128)

    def test_propose_rejected_without_picks(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = _store(tmp)
            report = store.propose_policy(0.5, 0.5)
            self.assertFalse(report["accepted"])
            self.assertEqual(report["reason"], "no confirmed picks yet")
            self.assertEqual(report["policy"], {"overlap": 0.5, "recency": 0.5})

    def test_propose_accepts_strict_improvement_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = _store(tmp)
            a, b = "a" * 32, "b" * 32
            # Old policy (lexical only): a wins both picks. The confirmed
            # winner is b: recency flips it strictly first.
            for _ in range(2):
                _pick_line(tmp, b, [
                    {"id": a, "similarity": 1.0, "decay": 0.5, "overlap": 0.9},
                    {"id": b, "similarity": 0.4, "decay": 1.0, "overlap": 0.1},
                ])
            report = store.propose_policy(0.0, 1.0)
            self.assertTrue(report["accepted"], report)
            self.assertEqual(report["old_wins"], 0)
            self.assertEqual(report["new_wins"], 2)
            policy = json.loads((Path(tmp) / "memory-policy.json").read_text(encoding="utf-8"))
            self.assertEqual(policy, {"overlap": 0.0, "recency": 1.0})
            self.assertEqual(store.search_policy(), {"overlap": 0.0, "recency": 1.0})

    def test_propose_rejects_regression_with_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = _store(tmp)
            a, b = "a" * 32, "b" * 32
            # Winner a wins under the old policy; punishing recency keeps a
            # in front (its decay is 1.0), so nothing improves.
            _pick_line(tmp, a, [
                {"id": a, "similarity": 1.0, "decay": 1.0, "overlap": 0.9},
                {"id": b, "similarity": 0.4, "decay": 0.5, "overlap": 0.1},
            ])
            report = store.propose_policy(0.0, -1.0)
            self.assertFalse(report["accepted"])
            self.assertIn("improvement", report["reason"])
            self.assertLessEqual(report["new_wins"], report["old_wins"])
            self.assertFalse((Path(tmp) / "memory-policy.json").is_file())

    def test_propose_clamps_and_rejects_nonfinite(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = _store(tmp)
            with self.assertRaises(ValueError):
                store.propose_policy(float("nan"), 0.0)
            with self.assertRaises(ValueError):
                store.propose_policy("0.5", 0.0)
            report = store.propose_policy(5.0, -3.0)
            self.assertEqual(report["policy"], {"overlap": 1.0, "recency": -1.0})
            self.assertFalse(report["accepted"])

    def test_stats_expose_policy_and_pick_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = _store(tmp)
            stats = store.stats()
            self.assertEqual(stats["search_policy"], {"overlap": 0.0, "recency": 0.0})
            self.assertEqual(stats["confirmed_picks"], 0)


if __name__ == "__main__":
    unittest.main()


class AuditorAdversarialTests(unittest.TestCase):
    """Adversarial audit of the learnable memory gate."""

    def _store(self, tmp):
        return MemoryStore(Path(tmp) / "memory.sqlite3", max_rows=200)

    # 1. Hostile policy files degrade to the default, never crash search.
    def test_hostile_policy_files_never_crash(self):
        for payload in ("garbage", "[]", '{"overlap": "hi", "recency": 0.1}',
                        '{"overlap": NaN}', '{"overlap": Infinity}'):
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "memory-policy.json").write_text(payload, encoding="utf-8")
                store = self._store(tmp)
                store.remember("brown fox jumps", kind="note", context="a")
                self.assertEqual(store.search_policy(), {"overlap": 0.0, "recency": 0.0})
                for row in store.search("fox", k=2):
                    self.assertAlmostEqual(row["score"],
                                           row["similarity"] * row["decay"], places=12)

    def test_policy_file_clamps_finite_huge_and_fills_missing_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "memory-policy.json").write_text(
                '{"overlap": 1e300, "recency": -1e300}', encoding="utf-8")
            store = self._store(tmp)
            self.assertEqual(store.search_policy(), {"overlap": 1.0, "recency": -1.0})
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "memory-policy.json").write_text('{"overlap": 0.2}', encoding="utf-8")
            store = self._store(tmp)
            self.assertEqual(store.search_policy(), {"overlap": 0.2, "recency": 0.0})

    # 2/3/4/6. Hostile pick lines: skipped honestly, never a crash, never an
    # inflated accept. Receipts play no role anywhere in the gate.
    def test_hostile_picks_never_crash_nor_inflate(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            lines = [
                "not json at all",
                json.dumps({"query": "q", "winner": "a" * 32}),
                json.dumps({"query": "q", "candidates": [], "winner": "a" * 32}),
                json.dumps({"query": "q", "candidates": [
                    {"id": "b" * 32, "similarity": float("nan"), "decay": 1.0,
                     "overlap": 0.0}], "winner": "b" * 32}),
                json.dumps({"query": "q", "candidates": [
                    {"id": "c" * 32, "similarity": {"x": 1}, "decay": 1.0,
                     "overlap": 0.0}], "winner": "c" * 32}),
                json.dumps({"query": "q", "candidates": [
                    {"id": "d" * 32, "similarity": 0.5, "decay": 1.0,
                     "overlap": 0.0}], "winner": "e" * 32}),
                json.dumps({"query": "q", "candidates": [
                    {"id": "f" * 32, "similarity": float("inf"), "decay": 1.0,
                     "overlap": 0.0}], "winner": "f" * 32}),
            ]
            (Path(tmp) / "memory-picks.jsonl").write_text("\n".join(lines), encoding="utf-8")
            report = store.propose_policy(0.5, 0.5)  # must not raise
            self.assertIn("accepted", report)
            self.assertFalse(report["accepted"], report)

    # 3. Ties are rejected.
    def test_ties_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            winner = "a" * 32
            other = "b" * 32
            candidates = [
                {"id": winner, "similarity": 0.5, "decay": 1.0, "overlap": 0.0},
                {"id": other, "similarity": 0.5, "decay": 1.0, "overlap": 0.0},
            ]
            _pick_line(tmp, winner, candidates)
            report = store.propose_policy(0.2, 0.0)
            self.assertFalse(report["accepted"])
            self.assertEqual(report["old_wins"], report["new_wins"])

    # 5. Only the CURRENT search context is pickable.
    def test_confirm_requires_current_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            store.remember("apple pie crust", kind="note", context="a")
            store.remember("banana split cream", kind="note", context="b")
            first = store.search("apple", k=1, context="a")
            apple_id = first[0]["id"]
            store.search("banana", k=1, context="b")  # overwrites the context
            stale = store.confirm_pick(apple_id)
            self.assertFalse(stale["picked"])
            self.assertIn("candidates", stale["reason"])

    # 7. Default ranking is bit-identical to similarity*decay ordering.
    def test_default_ranking_bit_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            texts = ["alpha beta", "alpha gamma", "beta gamma delta",
                     "alpha beta gamma", "delta epsilon"]
            for text in texts:
                store.remember(text, kind="note", context="a")
            result = store.search("alpha beta", k=5)
            expected = sorted(
                result, key=lambda row: (-(row["similarity"] * row["decay"]), row["id"]))
            self.assertEqual([row["id"] for row in result],
                             [row["id"] for row in expected])
            for row in result:
                self.assertEqual(row["score"], row["similarity"] * row["decay"])

    # 8. Concurrent searches: atomic context writes, no corruption.
    def test_concurrent_searches_do_not_corrupt_context(self):
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            store.remember("alpha beta", kind="note", context="a")
            errors = []

            def worker():
                try:
                    for _ in range(6):
                        store.search("alpha", k=2)
                except Exception as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            context = json.loads((Path(tmp) / "memory-search-context.json").read_text(encoding="utf-8"))
            self.assertIsInstance(context.get("candidates"), list)

    # 9. The picks ledger stays capped at 128 across many confirms.
    def test_picks_cap_across_many_confirms(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            store.remember("alpha beta", kind="note", context="a")
            store.remember("gamma delta", kind="note", context="a")
            for _ in range(300):
                result = store.search("alpha", k=2)
                store.confirm_pick(result[0]["id"])
            self.assertEqual(len(store._load_picks()), 128)

    # 10. Weight clamping is applied before gating.
    def test_propose_clamps_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            report = store.propose_policy(2.5, -3.0)
            self.assertFalse(report["accepted"])  # no picks yet
            self.assertEqual(report["policy"], {"overlap": 1.0, "recency": -1.0})

    # 2b. A huge picks ledger cannot blow up the replay.
    def test_oversized_picks_ledger_is_refused_not_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            blob = (json.dumps({"query": "q", "candidates": [], "winner": "a" * 32}) + "\n") * 400000
            (Path(tmp) / "memory-picks.jsonl").write_text(blob, encoding="utf-8")
            report = store.propose_policy(0.1, 0.1)  # must not raise or hang
            self.assertFalse(report["accepted"])
