import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import omni_harness


class OmniGatewaySecurityTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0),
                                          omni_harness.create_omni_http_handler("state", token="secret"))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _post(self, headers):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/omni/plan",
                                     data=json.dumps({"prompt": "hi"}).encode(),
                                     headers={"Content-Type": "application/json", **headers},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def test_post_requires_token_and_accepts_it(self):
        status, _ = self._post({})
        self.assertEqual(status, 401)
        status, body = self._post({"X-Qwen-Token": "secret"})
        self.assertEqual(status, 200, body[:200])

    def test_non_loopback_gateway_requires_token(self):
        with self.assertRaises(ValueError):
            omni_harness.serve_omni_gateway(host="0.0.0.0", port=0, token="", state_dir="state")


if __name__ == "__main__":
    unittest.main()
