"""Multi-model routing: env-gated, validated, reloaded, off by default."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning.model_router import MultiModelRouter


def _write_routes(tmp, rules=None, default=None):
    path = Path(tmp) / "routes.json"
    path.write_text(json.dumps({"rules": rules or [],
                                "default": default or {"base_url": None, "model": None}}))
    return str(path)


class ModelRouterTests(unittest.TestCase):
    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(MultiModelRouter.from_env())

    def test_kind_rule_wins_before_model_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_routes(tmp, rules=[
                {"match": {"kind": "integer_factorization"},
                 "upstream": {"base_url": "http://127.0.0.1:8092", "model": "factor-model"}},
                {"match": {"model": "factor-model"},
                 "upstream": {"base_url": "http://127.0.0.1:8093", "model": "other"}},
            ])
            router = MultiModelRouter(path)
            base, model = router.resolve("integer_factorization",
                                         "http://127.0.0.1:8091", "main")
            self.assertEqual((base, model), ("http://127.0.0.1:8092", "factor-model"))

    def test_model_rule_and_default_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_routes(tmp,
                                 rules=[{"match": {"model": "wanted"},
                                         "upstream": {"base_url": None, "model": "other-model"}}],
                                 default={"base_url": "http://127.0.0.1:8094", "model": None})
            router = MultiModelRouter(path)
            base, model = router.resolve(None, "http://127.0.0.1:8091", "main",
                                         requested_model="wanted")
            self.assertEqual((base, model), ("http://127.0.0.1:8091", "other-model"))
            base, model = router.resolve(None, "http://127.0.0.1:8091", "main")
            self.assertEqual((base, model), ("http://127.0.0.1:8094", "main"))

    def test_missing_or_broken_file_never_engages(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = MultiModelRouter(str(Path(tmp) / "nope.json"))
            base, model = router.resolve("k", "http://127.0.0.1:8091", "m")
            self.assertEqual((base, model), ("http://127.0.0.1:8091", "m"))
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json")
            router2 = MultiModelRouter(str(bad))
            base, model = router2.resolve("k", "http://127.0.0.1:8091", "m")
            self.assertEqual((base, model), ("http://127.0.0.1:8091", "m"))

    def test_validation_rejects_credentials_and_remote_https(self):
        with tempfile.TemporaryDirectory() as tmp:
            for upstream in ({"base_url": "http://user:pw@127.0.0.1:8091"},
                             {"base_url": "https://example.com"},
                             {"base_url": "http://127.0.0.1:8091?x=1"},
                             {"model": ""}):
                with self.subTest(upstream=upstream):
                    path = _write_routes(tmp, rules=[{"match": {"kind": "k"},
                                                      "upstream": upstream}])
                    router = MultiModelRouter(str(path))
                    # Invalid rules are dropped: resolution falls through.
                    base, model = router.resolve("k", "http://127.0.0.1:8091", "m")
                    self.assertEqual((base, model), ("http://127.0.0.1:8091", "m"))

    def test_remote_http_upstream_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_routes(tmp, rules=[{"match": {"kind": "k"},
                                              "upstream": {"base_url": "http://example.com:8091"}}])
            router = MultiModelRouter(str(path))
            base, model = router.resolve("k", "http://127.0.0.1:8091", "m")
            self.assertEqual((base, model), ("http://127.0.0.1:8091", "m"))

    def test_reload_on_mtime_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_routes(tmp)
            router = MultiModelRouter(path)
            base, model = router.resolve("k", "http://127.0.0.1:8091", "m")
            self.assertEqual(base, "http://127.0.0.1:8091")
            time.sleep(0.02)
            with open(path, "w", encoding="utf-8") as stream:
                json.dump({"rules": [{"match": {"kind": "k"},
                                      "upstream": {"base_url": "http://127.0.0.1:8095",
                                                  "model": "fresh"}}],
                           "default": {}}, stream)
            base, model = router.resolve("k", "http://127.0.0.1:8091", "m")
            self.assertEqual((base, model), ("http://127.0.0.1:8095", "fresh"))


if __name__ == "__main__":
    unittest.main()
