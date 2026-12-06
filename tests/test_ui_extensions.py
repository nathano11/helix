"""Agent-declared dashboard extensions: the read-only service endpoints
and the dashboard mount point that renders them.

The registry module is qwen_learning/extensions.py (public API fixed:
ui_panels(state_dir) and summary(state_dir)). These tests cover the HTTP
layer against a mocked registry module (the honest 403/503 paths included)
and end-to-end against the real registry and a temp state directory. The
page test follows tests/test_service.py: the served page must carry the
mount point and loader, and must stay textContent-only with no external
assets.
"""

import contextlib
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from qwen_learning.service import ServiceApp


def _real_extensions():
    """The fixed-API registry module, or None if it is not importable."""
    try:
        return importlib.import_module("qwen_learning.extensions")
    except ImportError:
        return None


SAMPLE_PANELS = [
    {
        "id": "sample_status",
        "title": "Sample status",
        "refresh_seconds": 30,
        "items": [
            {"label": "episodes", "endpoint": "/api/status", "path": "learning.episodes"},
            {"label": "memory rows", "endpoint": "/api/memory/stats", "path": "rows"},
        ],
    }
]

SUMMARY = {
    "tools": 1,
    "skills": 2,
    "ui_panels": 1,
    "tool_names": ["sample_tool"],
    "skill_names": ["sample_skill", "second_skill"],
    "panel_ids": ["sample_status"],
}

REAL_PANEL = {
    "id": "ops",
    "title": "Ops",
    "refresh_seconds": 30,
    "items": [
        {"label": "Capabilities", "endpoint": "/api/status", "path": "capabilities"},
        {"label": "Ledger total", "endpoint": "/api/learned", "path": "counts.total"},
    ],
}


def _snapshot(directory):
    """Every file under a state directory, by relative path and bytes."""
    root = Path(directory)
    return {str(path.relative_to(root)): path.read_bytes()
            for path in sorted(root.rglob("*")) if path.is_file()}


class FakeRegistry:
    """The fixed public API of qwen_learning.extensions, in-process."""

    def __init__(self, panels=None, summary=None, error=None):
        self.panels = SAMPLE_PANELS if panels is None else panels
        self.summary_payload = SUMMARY if summary is None else summary
        self.error = error
        self.calls = []

    def ui_panels(self, state_dir):
        self.calls.append(("ui_panels", Path(state_dir)))
        if self.error is not None:
            raise self.error
        return self.panels

    def summary(self, state_dir):
        self.calls.append(("summary", Path(state_dir)))
        if self.error is not None:
            raise self.error
        return self.summary_payload


@contextlib.contextmanager
def patch_registry(fake):
    """Patch the registry module the service imports. The real module's two
    public functions are patched in place; if it is not importable a stand-in
    module is installed for the duration of the block."""
    real = _real_extensions()
    if real is not None:
        with patch.object(real, "ui_panels", fake.ui_panels), \
                patch.object(real, "summary", fake.summary):
            yield
        return

    package = importlib.import_module("qwen_learning")
    module = types.ModuleType("qwen_learning.extensions")
    module.ui_panels = fake.ui_panels
    module.summary = fake.summary
    saved = sys.modules.get("qwen_learning.extensions")
    sys.modules["qwen_learning.extensions"] = module
    setattr(package, "extensions", module)
    try:
        yield
    finally:
        if saved is not None:
            sys.modules["qwen_learning.extensions"] = saved
        else:
            if sys.modules.get("qwen_learning.extensions") is module:
                sys.modules.pop("qwen_learning.extensions", None)
            if getattr(package, "extensions", None) is module:
                delattr(package, "extensions")


class ServiceCase(unittest.TestCase):
    """The service-page-test pattern: an in-process ServiceApp with a Mock
    workflow, the loopback Host header and the session token."""

    def setUp(self):
        self.workflow = Mock()
        self.workflow.learner.snapshot.return_value = {"episodes": 3}
        self.workflow.client.model = "test-model"
        self.workflow.client.base_url = "http://127.0.0.1:8091"
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.workflow.state_dir = self._directory.name
        self.app = ServiceApp(self.workflow, token="test-token")
        self.headers = {"Host": "127.0.0.1:8092", "X-Qwen-Token": "test-token"}

    def get(self, path, headers=None):
        code, content_type, raw = self.app.handle("GET", path, headers or self.headers)
        self.assertIn("application/json", content_type)
        return code, json.loads(raw)


class UiExtensionEndpointTests(ServiceCase):
    def test_panels_endpoint_requires_the_session_token(self):
        for headers in ({"Host": "127.0.0.1:8092"},
                        {"Host": "127.0.0.1:8092", "X-Qwen-Token": "wrong"}):
            with self.subTest(headers=headers):
                code, payload = self.get("/api/ui-extensions", headers)
                self.assertEqual(code, 403)
                self.assertIn("error", payload)

    def test_summary_endpoint_requires_the_session_token(self):
        for headers in ({"Host": "127.0.0.1:8092"},
                        {"Host": "127.0.0.1:8092", "X-Qwen-Token": "wrong"}):
            with self.subTest(headers=headers):
                code, payload = self.get("/api/extensions", headers)
                self.assertEqual(code, 403)
                self.assertIn("error", payload)

    def test_panels_endpoint_returns_the_sanitized_panels_from_the_state_dir(self):
        fake = FakeRegistry()
        with patch_registry(fake):
            code, payload = self.get("/api/ui-extensions")
        self.assertEqual(code, 200)
        self.assertEqual(payload, {"panels": SAMPLE_PANELS})
        self.assertEqual(fake.calls, [("ui_panels", Path(self.workflow.state_dir))])

    def test_summary_endpoint_returns_the_operator_summary(self):
        fake = FakeRegistry()
        with patch_registry(fake):
            code, payload = self.get("/api/extensions")
        self.assertEqual(code, 200)
        self.assertEqual(payload, SUMMARY)
        for key in ("tools", "skills", "ui_panels", "tool_names", "skill_names", "panel_ids"):
            self.assertIn(key, payload)
        self.assertEqual(fake.calls, [("summary", Path(self.workflow.state_dir))])

    def test_registry_failures_are_honest_503_json(self):
        for path in ("/api/ui-extensions", "/api/extensions"):
            for error in (OSError("access denied on C:/secret"), ValueError("corrupt state"),
                          TypeError("bad state shape"), ImportError("registry module missing")):
                with self.subTest(path=path, error=type(error).__name__):
                    with patch_registry(FakeRegistry(error=error)):
                        code, payload = self.get(path)
                    self.assertEqual(code, 503)
                    self.assertIn("error", payload)
                    self.assertIn("extension", payload["error"].lower())
                    # The honest 503 names the subsystem, not internal paths.
                    self.assertNotIn("secret", payload["error"])
                    self.assertNotIn("corrupt", payload["error"])

    def test_extension_endpoints_are_read_only(self):
        for path in ("/api/ui-extensions", "/api/extensions"):
            with self.subTest(path=path):
                with patch_registry(FakeRegistry()):
                    code, _content_type, _raw = self.app.handle(
                        "POST", path, self.headers | {"Content-Type": "application/json"}, b"{}")
                self.assertEqual(code, 404)

    def test_unknown_paths_stay_unknown(self):
        code, payload = self.get("/api/ui-extensionz")
        self.assertEqual(code, 404)
        self.assertIn("error", payload)


class RealRegistryTests(ServiceCase):
    """End-to-end against qwen_learning.extensions and a temp state directory."""

    def setUp(self):
        super().setUp()
        self.extensions = _real_extensions()
        if self.extensions is None:
            self.skipTest("qwen_learning.extensions is not importable yet")

    def seed_panel(self):
        result = self.extensions.save_ui_panel(self.workflow.state_dir, REAL_PANEL)
        self.assertTrue(result["saved"])
        return REAL_PANEL

    def test_panels_endpoint_serves_a_real_temp_registry_file(self):
        panel = self.seed_panel()
        code, payload = self.get("/api/ui-extensions")
        self.assertEqual(code, 200)
        self.assertEqual(payload["panels"], [panel])
        self.assertTrue((Path(self.workflow.state_dir) / "extensions" / "ui.json").is_file())

    def test_summary_endpoint_reports_the_real_temp_registry(self):
        panel = self.seed_panel()
        self.extensions.save_skill(self.workflow.state_dir,
                                   {"name": "probe_skill", "when": "when testing",
                                    "body": "Read the receipt before trusting the answer."})
        code, payload = self.get("/api/extensions")
        self.assertEqual(code, 200)
        self.assertEqual(set(payload),
                         {"tools", "skills", "ui_panels", "tool_names",
                          "skill_names", "panel_ids"})
        self.assertEqual(payload["tools"], 0)
        self.assertEqual(payload["skills"], 1)
        self.assertEqual(payload["ui_panels"], 1)
        self.assertEqual(payload["skill_names"], ["probe_skill"])
        self.assertEqual(payload["panel_ids"], [panel["id"]])

    def test_registry_reads_do_not_write_under_the_state_dir(self):
        self.seed_panel()
        state_dir = Path(self.workflow.state_dir)
        before = _snapshot(state_dir)
        self.get("/api/ui-extensions")
        self.get("/api/extensions")
        self.assertEqual(_snapshot(state_dir), before)

    def test_on_disk_panels_are_sanitized_and_bounded(self):
        base = Path(self.workflow.state_dir) / "extensions"
        base.mkdir()
        good = {"id": "good_panel", "title": "Good", "refresh_seconds": 30,
                "items": [{"label": "Tools", "endpoint": "/api/status", "path": "tools"}]}
        unsafe = {"id": "unsafe_panel", "title": "Unsafe", "refresh_seconds": 30,
                  "items": [{"label": "Steal", "endpoint": "http://evil.test/steal",
                             "path": "secret"}]}
        bounded = {"id": "bounded_panel", "title": "T" * 200, "refresh_seconds": 999999,
                   "items": [{"label": "L" * 200, "endpoint": "/api/status",
                              "path": "counts.total"}]}
        (base / "ui.json").write_text(
            json.dumps({"version": 1, "panels": [good, unsafe, bounded]}), encoding="utf-8")
        code, payload = self.get("/api/ui-extensions")
        self.assertEqual(code, 200)
        panels = {panel["id"]: panel for panel in payload["panels"]}
        self.assertIn("good_panel", panels)
        self.assertNotIn("unsafe_panel", panels)
        self.assertNotIn("evil.test", json.dumps(payload))
        self.assertIn("bounded_panel", panels)
        self.assertEqual(len(panels["bounded_panel"]["title"]), 80)
        self.assertEqual(len(panels["bounded_panel"]["items"][0]["label"]), 40)
        self.assertEqual(panels["bounded_panel"]["refresh_seconds"], 60)

    def test_corrupt_registry_file_is_an_honest_empty_panel_list(self):
        base = Path(self.workflow.state_dir) / "extensions"
        base.mkdir()
        (base / "ui.json").write_text("{not json", encoding="utf-8")
        code, payload = self.get("/api/ui-extensions")
        self.assertEqual(code, 200)
        self.assertEqual(payload, {"panels": []})
        code, summary = self.get("/api/extensions")
        self.assertEqual(code, 200)
        self.assertEqual(summary["ui_panels"], 0)
        self.assertEqual(summary["panel_ids"], [])


class UiExtensionPageTests(ServiceCase):
    def test_served_page_mounts_the_agent_extensions_loader(self):
        code, mime, page = self.app.handle("GET", "/", {"Host": "127.0.0.1:8092"})
        self.assertEqual(code, 200)
        self.assertIn("text/html", mime)
        for expected in (b'id="panel-agent-extensions"',
                         b'id="agentExtensions"',
                         b'id="extensionsRefresh"',
                         b'id="extensionsHint"',
                         b'id="extensionsSummary"',
                         b"async function loadAgentExtensions",
                         b"function tickAgentExtensions",
                         b"/api/ui-extensions",
                         b"/api/extensions",
                         b"EXT_DEFAULT_REFRESH=60",
                         b"EXT_MIN_REFRESH=5",
                         b"EXT_MAX_REFRESH=600",
                         b"textContent"):
            with self.subTest(expected=expected):
                self.assertIn(expected, page)
        self.assertIn(b'const TOKEN="test-token"', page)
        self.assertNotIn(b"__TOKEN__", page)
        self.assertNotIn(b"innerHTML", page)
        # no external assets: the dashboard stays a single self-contained page
        self.assertNotIn(b"<script src", page)
        self.assertNotIn(b"<link ", page)


if __name__ == "__main__":
    unittest.main()
