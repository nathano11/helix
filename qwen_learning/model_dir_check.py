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
    ``empty_weight_files: N``   N weight files exist but are zero bytes
    ``incomplete_download``     only partial (``*.incomplete``) downloads, no complete weights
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
    missing = empty = 0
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
    if missing:
        return False, f"missing_shards: {missing}"
    if empty:
        return False, f"empty_weight_files: {empty}"
    return True, "ok"


def _check_loose_weights(files: list[Path]) -> tuple[bool, int, int]:
    """Non-index weights. Returns (found_runnable, zero_byte_count, missing_gguf_parts).

    Split ``-0000N-of-0000M`` sets count only for ``.gguf`` (self-describing); split
    safetensors/bin shards are only valid through their index file.
    """
    empty = 0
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
                ggufs.setdefault(key, {})[int(m["idx"])] = size
            continue  # split safetensors/bin: need an index, never counted here
        if size == 0:
            empty += 1
            continue
        return True, empty, 0
    missing = 0
    for (_stem, n), parts in ggufs.items():
        good = sum(1 for i in range(1, n + 1) if parts.get(i, 0) > 0)
        if good == n:
            return True, empty, 0
        zero = sum(1 for i in range(1, n + 1) if parts.get(i) == 0)
        empty += zero
        missing += n - good - zero
    return False, empty, missing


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

    ok, empty, missing_parts = _check_loose_weights(files)
    if ok:
        return True, "ok"
    if missing_parts:
        return False, f"missing_shards: {missing_parts}"
    if empty:
        return False, f"empty_weight_files: {empty}"
    if _has_incomplete_markers(d):
        return False, "incomplete_download"
    if any(f.name.lower() in _METADATA_NAMES for f in files):
        return False, "config_only"
    return False, "no_weights"
