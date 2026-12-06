# Spark integration - verified findings (2026-12-05)

Every statement below was probed live over SSH (spark-a2c8.local,
Ubuntu 24.04 aarch64, NVIDIA GB10, driver 580.196.07).

## SearXNG - UP
- http://localhost:8080/search?q=test&format=json returns HTTP 200.
- The agent's search action defaults to http://192.168.68.68:8080 and
  parses the JSON results into title/url/snippet summaries; the URL is
  configurable via HELIX_SEARXNG_URL.

## Whisper (speech-to-text) - UP
- uvicorn whisper_server:app serves on 0.0.0.0:18030
  (run from ~/wyze/.venv).
- The endpoint is POST /transcribe taking RAW audio bytes
  (Content-Type: audio/wav, no multipart fields - verified against the
  openapi.json, which lists no parameters or request body).
- A live probe with garbage bytes returned {"ok":true,"text":"","elapsed_ms":385}
  - graceful, exactly as voice.transcribe expects.
- HELIX_VOICE_STT_URL defaults to http://192.168.68.68:18030/transcribe.

## Text-to-speech - NOT RUNNING
- No piper, no espeak-ng, no TTS daemon in the process list (only the
  whisper server and go2rtc-related services; port 8000 hosts an
  unrelated service).
- voice.speak() therefore shells out to HELIX_VOICE_TTS_CMD, defaulting
  to espeak-ng --stdin --stdout -w - (wav bytes on stdout). Installing
  espeak-ng on the Spark (apt install espeak-ng) makes the default work;
  otherwise point the env at any TTS that reads stdin text and writes
  wav to stdout.

## Blackwell GPU (cupy) - WORKS, honest measurement recorded
- cupy-cuda12x installs cleanly into a scratch venv (Python 3.12.3,
  aarch64): GPU compute verified (arange sum correct).
- Real measurement at the harness sieve granularity (131073 cells,
  540000 int64 scatter entries):
  * CPU numpy bincount: 0.983 ms per sieve
  * GPU scatter_add: 14.187 ms per sieve
  * bit-identical results (integer sums, order-independent)
- Verdict: at per-sieve granularity the GPU loses ~14x on the Spark too
  (host/device transfers dominate) - the same honest conclusion as the
  Windows RTX 5090 measurement. The GPU's real value remains larger
  NFS-style grids, which this probe now makes measurable on the Spark.
- The scratch venv lives at ~/cupy-probe; the ~/helix venv and the
  running serve were never touched.

## Context budget
- HELIX_MODEL_MAX_CONTEXT_TOKENS configures the neverending rolling
  window (default 131072; set it to 1048576 to use the Spark model's
  full 1M window). The window keeps turns until the fill limit (90% of
  the usable budget after a 10% output margin) and only then archives
  the oldest turns.


## Correction (verified 2026-12-05, after deploy)

- The earlier "SearXNG: UP at localhost:8080" probe was a false positive:
  port 8080 is open-webui, which answers any path with its SPA shell
  (HTTP 200 but no search results). No SearXNG existed on the Spark.
- A real SearXNG now runs as a docker container (searxng/searxng,
  --restart unless-stopped) on 127.0.0.1:8888 with formats html+json;
  HELIX_SEARXNG_URL points there and the /search action returns live
  JSON results end-to-end.
- Whisper STT verified end-to-end through the harness: a 1s silent wav
  returned {"ok": true, "text": "", "elapsed_ms": 2517}.
