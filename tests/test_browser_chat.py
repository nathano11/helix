"""Opt-in Chrome integration. Install Python Playwright and set HELIX_BROWSER_CHANNEL=chrome."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from qwen_learning.service import ServiceApp, make_handler
from qwen_learning.users import create_user
from qwen_learning.workflow import Workflow


def serve_browser():
    """Deliver production response headers/body over stdio for socket-restricted runners."""
    os.environ["HELIX_MODEL_MAX_CONTEXT_TOKENS"] = "1000000"
    with tempfile.TemporaryDirectory() as directory:
        create_user("reader", "browser-fixture-only", "operator", state_dir=directory)
        model = Mock(model="test-model", base_url="http://127.0.0.1:8091")

        def reply(messages, *, temperature=0, **_kwargs):
            if temperature != 0.37:
                raise ValueError("Saved temperature did not reach the model.")
            # Tools-on chat prepends a system prompt (and passes a tools kwarg),
            # so the turns are found by role, not by position/length.
            said = [m.get("content") for m in messages if m.get("role") == "assistant"]
            if "Browser smoke reply" in said:
                text = "Conversation retained."
            else:
                parts = [m for m in messages if m.get("role") == "user"][-1]["content"]
                assert isinstance(parts, list), "the attachment turn should carry content parts"
                assert any(p.get("type") == "text" and "Browser attachment content" in p.get("text", "")
                           for p in parts), "attachment text missing from the model transcript"
                assert any(p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/")
                           for p in parts), "attachment image missing from the model transcript"
                text = "Browser smoke reply"
            return [{"delta": text, "finish_reason": "stop", "usage": None, "stream_used": True}]

        model.chat_stream.side_effect = reply
        app = ServiceApp(Workflow(directory, client=model), token="test-token")
        handler_type = make_handler(app)
        for line in sys.stdin:
            req = json.loads(line)
            headers = req["headers"] | {"host": "127.0.0.1:8092"}
            status, content_type, data = app.handle(req["method"], req["path"], headers,
                                                   (req.get("body") or "").encode())
            handler = object.__new__(handler_type)
            handler.path = req["path"]
            handler.wfile = io.BytesIO()
            response_headers = {}
            handler.send_response = lambda code: None
            handler.send_header = response_headers.__setitem__
            handler.end_headers = lambda: None
            handler._respond(status, content_type, data)
            print(json.dumps({"id": req["id"], "status": status, "headers": response_headers,
                              "body": handler.wfile.getvalue().decode()}), flush=True)


@unittest.skipUnless(os.environ.get("HELIX_BROWSER_CHANNEL"), "opt in with HELIX_BROWSER_CHANNEL")
class ChatBrowserTests(unittest.TestCase):
    def test_chat_and_workspace_panels(self):
        from playwright._impl._driver import compute_driver_executable
        node, cli = compute_driver_executable()
        script = Path(__file__).with_name("browser_chat.cjs")
        subprocess.run([node, str(script), sys.executable, str(Path(cli).parent)],
                       cwd=script.parents[1], check=True, timeout=90)
