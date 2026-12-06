"""Neural memory embeddings: both /embeddings dialects, honest errors."""
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from qwen_learning.neural_embeddings import NeuralEmbeddings, provider_from_env
from unittest import mock


class _FakeEmbeddings(BaseHTTPRequestHandler):
    dialect = "llama"

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(size))
        if self.dialect == "llama" and "input" in payload and "content" not in payload:
            self.send_response(422)
            self.end_headers()
            return
        if self.dialect == "openai" and "content" in payload and "input" not in payload:
            self.send_response(422)
            self.end_headers()
            return
        body = ({"embedding": [0.5] * 8} if self.dialect == "llama"
                else {"data": [{"embedding": [0.5] * 8}]})
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _serve(dialect):
    handler = type("H", (_FakeEmbeddings,), {"dialect": dialect})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class NeuralEmbeddingsTests(unittest.TestCase):
    def test_llama_and_openai_dialects(self):
        for dialect in ("llama", "openai"):
            with self.subTest(dialect=dialect):
                server = _serve(dialect)
                try:
                    host, port = server.server_address
                    provider = NeuralEmbeddings(f"http://{host}:{port}", dimensions=8)
                    self.assertEqual(provider.embed("hello there"), [0.5] * 8)
                finally:
                    server.shutdown()
                    server.server_close()

    def test_dimension_mismatch_and_bad_config_fail_honestly(self):
        server = _serve("llama")
        try:
            host, port = server.server_address
            provider = NeuralEmbeddings(f"http://{host}:{port}", dimensions=16)
            with self.assertRaises(ValueError):
                provider.embed("x")
        finally:
            server.shutdown()
            server.server_close()
        with self.assertRaises(ValueError):
            NeuralEmbeddings("ftp://nope", dimensions=8)
        with self.assertRaises(ValueError):
            NeuralEmbeddings("http://127.0.0.1:1", dimensions=7)

    def test_provider_from_env_is_off_by_default(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(provider_from_env())

    def test_memory_store_accepts_the_neural_provider(self):
        from qwen_learning.memory import MemoryStore
        server = _serve("llama")
        try:
            host, port = server.server_address
            provider = NeuralEmbeddings(f"http://{host}:{port}", dimensions=8)
            with tempfile.TemporaryDirectory() as tmp:
                store = MemoryStore(tmp + "/memory.sqlite3", embedding_provider=provider)
                self.assertEqual(store.embedding_id, provider.identity)
                store.remember("the sky is blue", kind="note")
                hits = store.search("sky color", k=3)
                self.assertTrue(any("blue" in hit["text"] for hit in hits))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
