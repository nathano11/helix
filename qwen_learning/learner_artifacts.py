"""Portable learner artifacts for the HELIX harness.

Two small, dependency-light upgrades adapted from the homonculus learner work:
  - packed 2-bit (int2) quantization for learned scalar/array artifacts with
    honest, measured loss metrics (this is lossy; decision invariance is NOT
    claimed - the int8 decision-invariant gate lives elsewhere),
  - a rolling-CRC32 artifact guard that writes atomically and fails closed on
    a tampered/corrupted JSON artifact instead of loading it.

Both work with NumPy arrays or nested JSON-safe values and never touch the
network or the model.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import zlib
from typing import Any

import numpy as np

_FORMAT = "helix-int2-v1"


def _pack_codes(codes: np.ndarray) -> bytes:
    from .packed_int2 import _pack_2bit_codes
    return _pack_2bit_codes(codes)


def _unpack_codes(raw: bytes, count: int) -> np.ndarray:
    packed = np.frombuffer(raw, dtype=np.uint8)
    shifts = np.arange(0, 8, 2, dtype=np.uint8)
    return ((packed[:, None] >> shifts) & 3).ravel()[:count]


def quantize_int2(values: Any) -> dict[str, Any]:
    """Packed 4-level quantization with measured NMSE/R^2 and exact size accounting.

    The four levels are fitted by deterministic 1-D Lloyd iterations; the result
    is explicitly lossy and NEVER decision-invariant for a downstream gate.
    """
    arr = np.asarray(values, dtype=np.float64)
    flat = np.ascontiguousarray(arr.ravel())
    if flat.size == 0:
        raise ValueError("cannot quantize an empty artifact")
    levels = np.quantile(flat, [0.125, 0.375, 0.625, 0.875]).astype(np.float64)
    codes = np.zeros(flat.size, dtype=np.uint8)
    for _ in range(12):
        dist = np.abs(flat[:, None] - levels[None, :])
        codes = np.argmin(dist, axis=1).astype(np.uint8)
        for k in range(4):
            members = flat[codes == k]
            if members.size:
                levels[k] = float(members.mean())
        levels = np.sort(levels)
    q = levels[codes]
    err = flat - q
    var = float(np.var(flat))
    mse = float(np.mean(err ** 2))
    nmse = mse / var if var > 0 else mse
    raw = _pack_codes(codes)
    f64_bytes = int(flat.size * 8)
    return {
        "format": _FORMAT,
        "shape": list(arr.shape),
        "numel": int(flat.size),
        "levels": [float(x) for x in levels],
        "q2_hex": raw.hex(),
        "weight_bytes": len(raw),
        "weight_bytes_f64": f64_bytes,
        "compression_vs_f64": round(f64_bytes / max(1, len(raw)), 3),
        "mse": mse,
        "nmse": nmse,
        "r2": 1.0 - nmse,
        "lossy": True,
        "decision_invariant": False,
    }


def dequantize_int2(payload: dict[str, Any], *, device: str | None = None):
    """Restore float64 values as NumPy by default, or a torch tensor on device."""
    if payload.get("format") != _FORMAT:
        raise ValueError("unknown artifact quantization format")
    levels = np.asarray(payload["levels"], dtype=np.float64)
    count = int(payload["numel"])
    raw = bytes.fromhex(payload["q2_hex"])
    if count < 0 or len(raw) != (count + 3) // 4 or levels.shape != (4,):
        raise ValueError("invalid packed int2 length or codebook")
    if device is not None:
        import torch
        from .torch_int2 import decode_int2
        packed = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to(device)
        table = torch.from_numpy(levels).to(device)
        return decode_int2(packed, table, count).reshape(tuple(payload["shape"]))
    codes = _unpack_codes(raw, count)
    flat = levels[codes]
    return flat.reshape(tuple(payload["shape"]))


class RollingArtifactGuard:
    """Atomic JSON artifact checkpoint with a rolling CRC32 and fail-closed load.

    save() writes the JSON and a sidecar CRC32 over its canonical bytes; load()
    recomputes and raises on any mismatch instead of returning corrupt state.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.crc_path = Path(str(self.path) + ".crc32")

    @staticmethod
    def checksum(payload: Any) -> int:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return int(zlib.crc32(canonical.encode("utf-8")) & 0xFFFFFFFF)

    def save(self, payload: Any) -> dict[str, Any]:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(canonical)
        crc = int(zlib.crc32(canonical.encode("utf-8")) & 0xFFFFFFFF)
        self.crc_path.write_text(f"{crc:08x}", encoding="ascii")
        os.replace(tmp, self.path)
        return {"path": str(self.path), "crc32": crc, "bytes": len(canonical.encode("utf-8"))}

    def load(self) -> Any:
        if not self.path.exists() or not self.crc_path.exists():
            raise FileNotFoundError(f"artifact checkpoint missing: {self.path}")
        canonical = self.path.read_text(encoding="utf-8")
        expected = int(self.crc_path.read_text(encoding="ascii").strip(), 16)
        actual = int(zlib.crc32(canonical.encode("utf-8")) & 0xFFFFFFFF)
        if actual != expected:
            raise ValueError(
                f"artifact CRC mismatch ({actual:#010x} != {expected:#010x}); checkpoint rejected"
            )
        return json.loads(canonical)

    def verify(self) -> bool:
        try:
            self.load()
            return True
        except (ValueError, FileNotFoundError, KeyError, OSError):
            return False


class RollingWeightGuard:
    """CRC32 + atomic checkpoint for dicts of NumPy weight arrays.

    The equivalent of the homonculus learner checkpoint guard, native in HELIX:
    save() writes an npz plus a sidecar CRC over names/shapes/dtypes/bytes;
    load() recomputes it and fails closed on any tamper instead of partially
    restoring learner weights.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.meta_path = Path(str(self.path) + '.meta.json')

    @staticmethod
    def _flatten(state: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
        arrays: dict[str, np.ndarray] = {}
        meta: list[dict[str, object]] = []
        for name in sorted(state):
            arr = np.ascontiguousarray(np.asarray(state[name]))
            key = 'a' + str(len(arrays))
            arrays[key] = arr
            meta.append({'name': name, 'key': key, 'shape': list(arr.shape), 'dtype': str(arr.dtype)})
        return arrays, meta

    @staticmethod
    def checksum(state: dict[str, np.ndarray]) -> int:
        crc = 0
        for name in sorted(state):
            arr = np.ascontiguousarray(np.asarray(state[name]))
            crc = zlib.crc32(name.encode('utf-8'), crc)
            crc = zlib.crc32(str(arr.shape).encode('ascii'), crc)
            crc = zlib.crc32(str(arr.dtype).encode('ascii'), crc)
            crc = zlib.crc32(arr.tobytes(), crc)
        return int(crc & 0xFFFFFFFF)

    def save(self, state: dict[str, np.ndarray]) -> dict[str, object]:
        arrays, meta = self._flatten(state)
        crc = self.checksum(state)
        tmp = self.path.with_name(self.path.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez(fh, **arrays)
        self.meta_path.write_text(json.dumps({'crc32': crc, 'tensors': meta}), encoding='utf-8')
        os.replace(tmp, self.path)
        return {'path': str(self.path), 'crc32': crc, 'tensors': len(meta)}

    def load(self) -> dict[str, np.ndarray]:
        if not self.path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(f'weight checkpoint missing: {self.path}')
        meta = json.loads(self.meta_path.read_text(encoding='utf-8'))
        with np.load(self.path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
        state: dict[str, np.ndarray] = {}
        for item in meta['tensors']:
            arr = np.asarray(arrays[item['key']])
            if list(arr.shape) != list(item['shape']) or str(arr.dtype) != item['dtype']:
                raise ValueError('weight checkpoint tensor metadata mismatch')
            state[item['name']] = arr
        actual = self.checksum(state)
        expected = int(meta['crc32'])
        if actual != expected:
            raise ValueError(f'weight checkpoint CRC mismatch ({actual:#010x} != {expected:#010x}); rollback refused')
        return state

    def verify(self) -> bool:
        try:
            self.load()
            return True
        except (ValueError, FileNotFoundError, KeyError, OSError):
            return False
