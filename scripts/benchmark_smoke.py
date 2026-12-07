"""Check the HELIX benchmark URL with model discovery and one chat request."""
import argparse
import json
import os
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def check(base_url: str, model: str, api_key: str, timeout: float) -> dict:
    base_url = base_url.rstrip("/")
    parsed = urlsplit(base_url)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or
            parsed.username or parsed.password or parsed.query or parsed.fragment or
            not parsed.path.endswith("/v1")):
        raise ValueError("Use an HTTP(S) HELIX base URL ending in /v1.")

    def request(path, body=None):
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}
        data = json.dumps(body).encode() if body is not None else None
        req = Request(base_url + path, data=data, headers=headers)
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)

    models = request("/models")
    if model not in [item["id"] for item in models["data"]]:
        raise ValueError(f"The endpoint did not advertise model {model!r}.")
    started = time.monotonic()
    result = request("/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Name a primary color. Answer with one word."}],
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    })
    answer = result["choices"][0]["message"]
    if answer.get("role") != "assistant" or not (answer.get("content") or "").strip():
        raise ValueError("The endpoint returned no assistant text.")
    return {"endpoint": base_url, "model": model, "chat_ok": True,
            "elapsed_seconds": round(time.monotonic() - started, 2), "usage": result.get("usage")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8092/v1"))
    parser.add_argument("--model", default="helix")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("Set OPENAI_API_KEY to the HELIX inference credential.")
    try:
        print(json.dumps(check(args.base_url, args.model, api_key, args.timeout), indent=2))
    except (HTTPError, URLError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"Benchmark endpoint check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
