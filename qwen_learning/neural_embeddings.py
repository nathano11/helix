"""Neural memory embeddings through a local model server.

MemoryStore already accepts a caller-provided embedding provider; this
one speaks the two common /embeddings dialects (llama.cpp's {"content":
...} -> {"embedding": [...]} and OpenAI-style {"input": ...} ->
{"data": [{"embedding": [...]}]}) so the Spark's llama.cpp can replace
lexical hashing with real semantic retrieval. Honest failure mode: any
error raises, and the workflow falls back to lexical retrieval rather
than ever serving a mixed vector space.
"""
from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request

MAX_TEXT_CHARS = 8192


class NeuralEmbeddings:
    def __init__(self, url: str, model: str = "qwen4-35b-a3b",
                 dimensions: int = 1024, timeout: int = 30):
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ValueError("HELIX_MEMORY_EMBEDDINGS_URL must be an http(s) URL")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("embedding model name required")
        if type(dimensions) is not int or not 8 <= dimensions <= 4096:
            raise ValueError("embedding dimensions must be an integer from 8 through 4096")
        self.url = url.rstrip("/") + "/embeddings"
        self.model = model
        self.dimensions = dimensions
        self.timeout = timeout
        self.identity = "neural:" + model + ":" + str(dimensions)

    def embed(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("embed needs non-empty text")
        snippet = text[:MAX_TEXT_CHARS]
        # Both dialects are built UP FRONT as a tuple and the tuple itself
        # is iterated. A for-loop over a list holds an iterator over that
        # list object; rebinding the name inside the loop cannot feed the
        # exhausted iterator (the historical bug that dropped the OpenAI
        # retry and left "values" unbound). Iterating a prebuilt tuple
        # sends the llama.cpp dialect first, then the OpenAI dialect, and
        # breaks on the first successful parse.
        payloads = (
            ({"Content-Type": "application/json"},
             json.dumps({"content": snippet}).encode()),                     # llama.cpp dialect
            ({"Content-Type": "application/json"},
             json.dumps({"input": snippet, "model": self.model}).encode()),  # OpenAI-style dialect
        )
        values = None
        last_error = None
        for headers, raw in payloads:
            try:
                request = urllib.request.Request(self.url, data=raw, headers=headers)
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read(1 << 20))
                if isinstance(data, dict) and isinstance(data.get("embedding"), list):
                    values = data["embedding"]
                elif isinstance(data, dict) and isinstance(data.get("data"), list) and data["data"]:
                    values = data["data"][0].get("embedding")
                if not isinstance(values, list):
                    raise ValueError("embedding endpoint returned no vector")
                break
            except (urllib.error.HTTPError, ValueError, ConnectionError,
                    ConnectionResetError, ConnectionAbortedError,
                    TimeoutError) as exc:
                last_error = exc
                continue  # next dialect in the tuple
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise ValueError("embedding endpoint unreachable: " + str(exc)[:160]) from exc
        if values is None:
            raise ValueError("embedding endpoint returned no vector: " + str(last_error)[:160])
        if len(values) != self.dimensions:
            raise ValueError(f"embedding dimension mismatch: got {len(values)}, configured {self.dimensions}")
        if any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in values):
            raise ValueError("embedding returned nonfinite values")
        return [float(x) for x in values]


def provider_from_env():
    """Build the neural provider from HELIX_MEMORY_EMBEDDINGS_URL (+_MODEL,
    +_DIMENSIONS); None when unset so the lexical default stays default."""
    url = os.environ.get("HELIX_MEMORY_EMBEDDINGS_URL")
    if not url:
        return None
    model = os.environ.get("HELIX_MEMORY_EMBEDDINGS_MODEL", "qwen4-35b-a3b")
    try:
        dimensions = int(os.environ.get("HELIX_MEMORY_EMBEDDINGS_DIMENSIONS", "1024"))
    except ValueError:
        raise ValueError("HELIX_MEMORY_EMBEDDINGS_DIMENSIONS must be an integer")
    return NeuralEmbeddings(url, model=model, dimensions=dimensions)
