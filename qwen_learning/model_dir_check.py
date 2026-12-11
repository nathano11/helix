"""Single stdlib-only "is this model directory actually runnable?" check.

A directory that only holds ``config.json`` / tokenizer files (for example a parked
``huggingface-cli download`` of DeepSeek-V3) must never be selected, listed as available,
or loaded as a serving/training model.  Every caller that picks a local model directory
should go through :func:`check_model_dir_runnable` instead of ``Path.exists()`` / ``is_dir()``.

Deliberately imports nothing heavy (no torch / numpy) so scripts and runtimes can use it cheaply.

Reasons returned (second tuple element):
    ``ok``                      real, complete weights found
    ``not_a_directory``         path is missing or not a directory
    ``config_only``             config/tokenizer files but no weights at all
    ``no_weights``              nothing recognisable as weights (and no config/tokenizer either)
    ``missing_shards: N``       an index lists N shard files that are absent
    ``empty_weight_files: N``   N weight files exist but are zero bytes (or git-lfs pointers)
    ``stub_weight_files: N``    N weight files exist but are not real weights: an HTTP/HF error body
                                ("Entry not found", an HTML page), or content that fails the cheap
                                header check for its format (safetensors header length/``{``, GGUF
                                magic, ``.bin``/``.pt``/``.pth`` zip ``PK``, pickle ``0x80`` or a valid
                                safetensors header)
    ``incomplete_download``     only partial (``*.incomplete``) downloads, no complete weights

Only the first ~64 KB of a weight file is ever read, and nothing is written.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# Weight formats counted as a loadable single file (non-split).
_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".onnx", ".gguf"})
# Files that carry the model's *metadata* only.
_METADATA_NAMES = frozenset({
    "config.json", "generation_config.json", "model_index.json",
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
    "vocab.json", "merges.txt", "special_tokens_map.json",
})
# Training-state blobs that share a weight extension but are not model weights.
_NON_WEIGHT_NAMES = frozenset({
    "training_args.bin", "optimizer.pt", "scheduler.pt", "scaler.pt",
})
# LoRA adapters and per-rank trainer state are not a runnable *base* model.
_NON_WEIGHT_PREFIXES = ("rng_state", "adapter_model")
_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{2,6})-of-(?P<n>\d{2,6})(?P<ext>\.[A-Za-z0-9]+)$", re.IGNORECASE)
_INDEX_SUFFIXES = (".safetensors.index.json", ".bin.index.json")


def _is_partial_name(name: str) -> bool:
    low = name.lower()
    return low.endswith((".incomplete", ".lock", ".tmp", ".part"))


def _size(p: Path) -> int:
    """Size of a real (following symlinks) regular file, else -1.

    A git-lfs pointer stub (a ~130-byte text file standing in for the blob) reports 0.
    """
    try:
        if not p.is_file():
            return -1
        n = p.stat().st_size
        if 0 < n < 512:
            with p.open("rb") as fh:
                if fh.read(40).startswith(b"version https://git-lfs"):
                    return 0
        return n
    except OSError:
        return -1


_HEAD_BYTES = 64 * 1024
_SAFETENSORS_MAX_HEADER = 100 * 1024 * 1024
_TEXT_STUB_PREFIXES = (b"entry not found", b"<!doctype", b"<html", b"version https://git-lfs")


def _has_safetensors_header(head: bytes, size: int) -> bool:
    """u64-LE header length N with 2 <= N <= 100 MB, N + 8 <= file size, and the header starts with ``{``."""
    if len(head) < 9:
        return False
    n = int.from_bytes(head[:8], "little")
    return 2 <= n <= _SAFETENSORS_MAX_HEADER and n + 8 <= size and head[8:9] == b"{"


def _is_stub_weight(p: Path, size: int) -> bool:
    """True when a non-empty "weight" file is demonstrably not real weights (cheap, read-only).

    ``size`` is the file size from :func:`_size` (> 0).  Reads at most ``_HEAD_BYTES``.
    Unreadable files are *not* flagged (we only reject what we can positively identify as fake).
    """
    try:
        with p.open("rb") as fh:
            head = fh.read(_HEAD_BYTES)
    except OSError:
        return False
    if head.lstrip(b"\xef\xbb\xbf \t\r\n")[:32].lower().startswith(_TEXT_STUB_PREFIXES):
        return True  # HF/HTTP error body, HTML page, or git-lfs pointer
    suffix = p.suffix.lower()
    if suffix == ".safetensors":
        return not _has_safetensors_header(head, size)
    if suffix == ".gguf":
        return head[:4] != b"GGUF"
    if suffix in (".bin", ".pt", ".pth"):
        # zip / pickle checkpoints, or safetensors-format data that merely uses a .bin/.pt name
        return not (head[:2] == b"PK" or head[:1] == b"\x80" or _has_safetensors_header(head, size))
    return False  # e.g. .onnx: no cheap universal magic; only the text-stub test above applies


def _has_incomplete_markers(d: Path) -> bool:
    try:
        if any(c.name.lower().endswith(".incomplete") for c in d.iterdir()):
            return True
        cache = d / ".cache"
        if cache.is_dir() and any(True for _ in cache.rglob("*.incomplete")):
            return True
    except OSError:
        pass
    return False


def _check_index(d: Path, index_path: Path) -> tuple[bool, str]:
    try:
        wm = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
    except (OSError, ValueError, AttributeError):
        return False, "no_weights"
    if not isinstance(wm, dict) or not wm:
        return False, "no_weights"
    shards = {str(v) for v in wm.values()}
    missing = empty = stub = 0
    for name in shards:
        # Shard names must be relative paths that stay inside the directory.
        norm = name.replace("\\", "/")
        if not name or norm.startswith("/") or ".." in norm.split("/") or ":" in name:
            missing += 1
            continue
        size = _size(d / name)
        if size < 0:
            missing += 1
        elif size == 0:
            empty += 1
        elif _is_stub_weight(d / name, size):
            stub += 1
    if missing:
        return False, f"missing_shards: {missing}"
    if empty:
        return False, f"empty_weight_files: {empty}"
    if stub:
        return False, f"stub_weight_files: {stub}"
    return True, "ok"


def _check_loose_weights(files: list[Path]) -> tuple[bool, int, int, int]:
    """Non-index weights. Returns (found_runnable, zero_byte_count, missing_gguf_parts, stub_count).

    Split ``-0000N-of-0000M`` sets count only for ``.gguf`` (self-describing); split
    safetensors/bin shards are only valid through their index file.  A gguf part that is a stub
    is recorded as -1 (neither present nor merely empty).
    """
    empty = stub = 0
    ggufs: dict[tuple[str, int], dict[int, int]] = {}
    for f in files:
        low = f.name.lower()
        if (
            _is_partial_name(low)
            or low in _NON_WEIGHT_NAMES
            or low.startswith(_NON_WEIGHT_PREFIXES)
            or f.suffix.lower() not in _WEIGHT_SUFFIXES
        ):
            continue
        size = _size(f)
        if size < 0:
            continue
        m = _SPLIT_RE.match(f.name)
        if low.startswith("mmproj") and f.suffix.lower() == ".gguf":
            continue  # a vision projector alone is not a language model
        if m:
            if f.suffix.lower() == ".gguf" and int(m["n"]) >= 1:
                key = (m["stem"].lower(), int(m["n"]))
                part = size
                if size > 0 and _is_stub_weight(f, size):
                    part = -1
                ggufs.setdefault(key, {})[int(m["idx"])] = part
            continue  # split safetensors/bin: need an index, never counted here
        if size == 0:
            empty += 1
            continue
        if _is_stub_weight(f, size):
            stub += 1
            continue
        return True, empty, 0, stub
    missing = 0
    for (_stem, n), parts in ggufs.items():
        good = sum(1 for i in range(1, n + 1) if parts.get(i, 0) > 0)
        if good == n:
            return True, empty, 0, stub
        zero = sum(1 for i in range(1, n + 1) if parts.get(i) == 0)
        bad = sum(1 for i in range(1, n + 1) if parts.get(i) == -1)
        empty += zero
        stub += bad
        missing += n - good - zero - bad
    return False, empty, missing, stub


def check_model_dir_runnable(path: str | Path) -> tuple[bool, str]:
    """Return ``(runnable, reason)``; runnable only when real, complete weights exist.

    If the directory itself has no weights at all (``config_only`` / ``no_weights``) it is still
    accepted when at least one immediate, non-hidden subfolder is itself runnable (e.g. unsloth
    ``<repo>/UD-Q8_K_XL/*.gguf`` layouts).  That fallback goes exactly one level deep.
    """
    ok, reason = _check_dir(path)
    if ok or reason not in ("config_only", "no_weights"):
        return ok, reason
    d = Path(path).expanduser()
    if (d / "model_index.json").is_file() and any(
        c.is_dir() and (c / "config.json").is_file() for c in d.iterdir() if not c.name.startswith(".")
    ):
        return ok, reason  # diffusers roots are judged by _check_dir's component rule only
    try:
        subs = sorted(c for c in d.iterdir() if c.is_dir() and not c.name.startswith("."))
    except OSError:
        return ok, reason
    if any(_check_dir(sub)[0] for sub in subs):
        return True, "ok"
    return ok, reason


def _check_dir(path: str | Path) -> tuple[bool, str]:
    """Single-directory check (no subfolder fallback)."""
    d = Path(path).expanduser()
    if not d.is_dir():
        return False, "not_a_directory"
    try:
        entries = [c for c in d.iterdir() if not c.name.startswith(".")]
    except OSError:
        return False, "not_a_directory"
    files = [c for c in entries if c.is_file()]

    # Diffusers-style layout: every component folder that has a config.json needs weights.
    # (A bare model_index.json with top-level weights and no component folders falls through
    # to the normal weight checks below.)
    comps = [c for c in entries if c.is_dir() and (c / "config.json").is_file()]
    if (d / "model_index.json").is_file() and comps:
        for comp in sorted(comps):
            ok, reason = _check_dir(comp)
            if not ok:
                return False, reason
        return True, "ok"

    # Sharded checkpoints: every shard named by the index must exist and be non-empty.
    index_reasons: list[str] = []
    for f in files:
        if f.name.lower().endswith(_INDEX_SUFFIXES):
            ok, reason = _check_index(d, f)
            if ok:
                return True, "ok"
            index_reasons.append(reason)

    # An index is the declared truth for the shard set: a broken index is never "rescued" by a
    # stray loose weight file sitting next to it.
    if index_reasons:
        return False, index_reasons[0]

    ok, empty, missing_parts, stub = _check_loose_weights(files)
    if ok:
        return True, "ok"
    if missing_parts:
        return False, f"missing_shards: {missing_parts}"
    if empty:
        return False, f"empty_weight_files: {empty}"
    if stub:
        return False, f"stub_weight_files: {stub}"
    if _has_incomplete_markers(d):
        return False, "incomplete_download"
    if any(f.name.lower() in _METADATA_NAMES for f in files):
        return False, "config_only"
    return False, "no_weights"
