#!/usr/bin/env python3
"""Extract the native Qwen4 MTP (multi-token prediction) head from an HF checkpoint.

Copies every ``mtp.*`` tensor (plus any nextn/eh_proj/enorm/hnorm/shared_head
names) from the original HF safetensors shards into a single
``<dst>/mtp_head.safetensors`` next to a compressed model, with a
``<dst>/mtp_head.json`` manifest.

Sources:
  * a local directory containing ``model.safetensors.index.json`` (or a single
    ``model.safetensors``), or
  * ``ssh://<host>/<abs path>``: read-only RANGED reads. Only the 8-byte header
    length + JSON header of each needed shard and the exact byte range of each
    selected tensor are streamed over ``ssh <host> python3 -``. Nothing is
    written on the remote host and whole shards are never copied.

Output:
  * Non-expert tensors keep their source dtype (BF16) and original key names.
  * With ``--experts-dtype fp8`` (default) each fused 3D expert tensor
    (``*.mlp.experts.gate_up_proj`` / ``*.mlp.experts.down_proj``) is stored as
    ``float8_e4m3fn`` with per-output-row float32 scales in ``<key>_scale``
    (shape = tensor shape minus the last dim). scale = rowwise absmax / 448
    (clamped to >= 1e-12); dequant = fp8.float() * scale[..., None].
  * Files are written atomically (temp file + rename).

Usage:
  python scripts/extract_mtp_head.py \\
      --src ssh://nathanPC/home/nollspark/models/Qwen4-35B-A3B-HF \\
      --dst C:/code/HELIX-v0.3/state/compressed/Qwen4-35B-A3B-E8-IQHQ \\
      [--experts-dtype fp8|bf16] [--dry-run] [--verify]

CPU only; heavy imports (torch, safetensors) are lazy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

FORMAT = "helix.qwen4_mtp_head.v1"
OUT_NAME = "mtp_head.safetensors"
MANIFEST_NAME = "mtp_head.json"
FP8_MAX = 448.0
SCALE_MIN = 1e-12

SELECT_PREFIXES = ("mtp.",)
SELECT_SUBSTRINGS = ("nextn", "eh_proj", "enorm", "hnorm", "shared_head")
EXPERT_SUFFIXES = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")

# safetensors dtype string -> (itemsize, torch dtype attribute name)
ST_DTYPES: dict[str, tuple[int, str]] = {
    "BF16": (2, "bfloat16"),
    "F16": (2, "float16"),
    "F32": (4, "float32"),
    "F64": (8, "float64"),
    "I64": (8, "int64"),
    "I32": (4, "int32"),
    "I16": (2, "int16"),
    "I8": (1, "int8"),
    "U8": (1, "uint8"),
    "BOOL": (1, "bool"),
    "F8_E4M3": (1, "float8_e4m3fn"),
    "F8_E5M2": (1, "float8_e5m2"),
}

# Remote helper programs, fed to ``python3 -`` on stdin (no quoting games).
_REMOTE_HEADERS = r"""
import json, struct, sys, os
root = sys.argv[1]
names = sys.argv[2:]
out = {}
idx = os.path.join(root, "model.safetensors.index.json")
if not names:
    if os.path.exists(idx):
        with open(idx, "rb") as f:
            out["__index__"] = json.load(f)
    elif os.path.exists(os.path.join(root, "model.safetensors")):
        out["__index__"] = None
    else:
        sys.stderr.write("no model.safetensors.index.json or model.safetensors in %s\n" % root)
        sys.exit(3)
else:
    for n in names:
        with open(os.path.join(root, n), "rb") as f:
            (hl,) = struct.unpack("<Q", f.read(8))
            out[n] = {"header_len": hl, "header": json.loads(f.read(hl))}
sys.stdout.write(json.dumps(out))
"""

_REMOTE_RANGES = r"""
import sys
path = sys.argv[1]
vals = [int(v) for v in sys.argv[2:]]
out = sys.stdout.buffer
with open(path, "rb") as f:
    for i in range(0, len(vals), 2):
        off, n = vals[i], vals[i + 1]
        f.seek(off)
        while n > 0:
            b = f.read(min(n, 8 << 20))
            if not b:
                sys.stderr.write("short read in %s at %d\n" % (path, off))
                sys.exit(4)
            out.write(b)
            n -= len(b)
out.flush()
"""


def log(msg: str) -> None:
    print(msg, flush=True)


class Source:
    """Read-only access to a sharded safetensors checkpoint (local or ssh)."""

    def __init__(self, spec: str) -> None:
        self.spec = spec
        if spec.startswith("ssh://"):
            rest = spec[len("ssh://"):]
            host, sep, path = rest.partition("/")
            if not host or not sep or not path:
                raise SystemExit(f"error: bad ssh source {spec!r}; want ssh://host/abs/path")
            self.host: str | None = host
            self.root = "/" + path.rstrip("/")
        else:
            self.host = None
            self.root = str(Path(spec))
            if not Path(self.root).is_dir():
                raise SystemExit(f"error: source directory not found: {spec}")

    # -- ssh plumbing -------------------------------------------------------
    def _ssh_cmd(self, args: list[str]) -> list[str]:
        assert self.host is not None
        remote = "python3 - " + " ".join(shlex.quote(a) for a in args)
        return ["ssh", "-o", "BatchMode=yes", self.host, remote]

    def _ssh_run(self, program: str, args: list[str]) -> bytes:
        proc = subprocess.run(self._ssh_cmd(args), input=program.encode(), capture_output=True)
        if proc.returncode != 0:
            raise SystemExit(
                f"error: ssh {self.host} failed (rc={proc.returncode}): "
                f"{proc.stderr.decode(errors='replace').strip()}"
            )
        return proc.stdout

    # -- public API ---------------------------------------------------------
    def weight_map(self) -> dict[str, str]:
        if self.host:
            data = json.loads(self._ssh_run(_REMOTE_HEADERS, [self.root]))
            index = data["__index__"]
        else:
            idx = Path(self.root) / "model.safetensors.index.json"
            if idx.exists():
                index = json.loads(idx.read_text(encoding="utf-8"))
            elif (Path(self.root) / "model.safetensors").exists():
                index = None
            else:
                raise SystemExit(f"error: no model.safetensors.index.json or model.safetensors in {self.root}")
        if index is None:
            hdr = self.headers(["model.safetensors"])["model.safetensors"]["header"]
            return {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        return dict(index["weight_map"])

    def headers(self, shards: list[str]) -> dict[str, dict[str, Any]]:
        if not shards:
            return {}
        if self.host:
            return json.loads(self._ssh_run(_REMOTE_HEADERS, [self.root, *shards]))
        out: dict[str, dict[str, Any]] = {}
        for n in shards:
            with open(Path(self.root) / n, "rb") as f:
                (hl,) = struct.unpack("<Q", f.read(8))
                out[n] = {"header_len": hl, "header": json.loads(f.read(hl))}
        return out

    def read_ranges(self, shard: str, ranges: list[tuple[int, int]]) -> list[bytearray]:
        """Read absolute (offset, length) byte ranges from one shard."""
        bufs = [bytearray(n) for _, n in ranges]
        total = sum(n for _, n in ranges)
        if self.host:
            args = [f"{self.root}/{shard}"]
            for off, n in ranges:
                args += [str(off), str(n)]
            proc = subprocess.Popen(
                self._ssh_cmd(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            assert proc.stdin and proc.stdout and proc.stderr
            proc.stdin.write(_REMOTE_RANGES.encode())
            proc.stdin.close()
            done = 0
            t0 = time.time()
            last = t0
            for buf in bufs:
                mv = memoryview(buf)
                pos = 0
                while pos < len(buf):
                    got = proc.stdout.readinto(mv[pos:])
                    if not got:
                        err = proc.stderr.read().decode(errors="replace").strip()
                        proc.wait()
                        raise SystemExit(f"error: short ranged read from {shard}: {err}")
                    pos += got
                    done += got
                    now = time.time()
                    if total > (64 << 20) and now - last > 5:
                        last = now
                        log(f"    {shard}: {done / 2**20:.0f}/{total / 2**20:.0f} MiB "
                            f"({done / 2**20 / max(now - t0, 1e-6):.0f} MiB/s)")
            rest = proc.stdout.read()
            err = proc.stderr.read().decode(errors="replace").strip()
            rc = proc.wait()
            if rc != 0 or rest:
                raise SystemExit(f"error: ranged read from {shard} failed (rc={rc}, extra={len(rest)}): {err}")
        else:
            with open(Path(self.root) / shard, "rb") as f:
                for (off, n), buf in zip(ranges, bufs):
                    f.seek(off)
                    if f.readinto(buf) != n:
                        raise SystemExit(f"error: short read from {shard} at {off}")
        return bufs


def is_selected(key: str) -> bool:
    return key.startswith(SELECT_PREFIXES) or any(s in key for s in SELECT_SUBSTRINGS)


def is_expert(key: str, shape: list[int]) -> bool:
    return len(shape) == 3 and key.endswith(EXPERT_SUFFIXES)


def nbytes_of(dtype: str, shape: list[int]) -> int:
    n = ST_DTYPES[dtype][0]
    for d in shape:
        n *= d
    return n


def collect(src: Source) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return ({key: info}, shard headers) for every selected tensor."""
    wmap = src.weight_map()
    keys = sorted(k for k in wmap if is_selected(k))
    if not keys:
        raise SystemExit(
            f"error: no MTP tensors found in {src.spec} (looked for prefixes {SELECT_PREFIXES} "
            f"and substrings {SELECT_SUBSTRINGS})"
        )
    shards = sorted({wmap[k] for k in keys})
    hdrs = src.headers(shards)
    info: dict[str, dict[str, Any]] = {}
    for k in keys:
        shard = wmap[k]
        h = hdrs[shard]
        meta = h["header"].get(k)
        if meta is None:
            raise SystemExit(f"error: {k} listed in index for {shard} but missing from its header")
        dtype = meta["dtype"]
        if dtype not in ST_DTYPES:
            raise SystemExit(f"error: unsupported dtype {dtype} for {k}")
        start, end = meta["data_offsets"]
        shape = list(meta["shape"])
        if end - start != nbytes_of(dtype, shape):
            raise SystemExit(f"error: byte size mismatch for {k}: {end - start} vs {dtype}{shape}")
        info[k] = {
            "shard": shard,
            "dtype": dtype,
            "shape": shape,
            "offset": 8 + h["header_len"] + start,
            "nbytes": end - start,
        }
    return info, hdrs


def quantize_fp8_rows(t: Any) -> tuple[Any, Any]:
    """Per-output-row (last dim reduced) fp8 e4m3 quantisation, chunked over dim 0."""
    import torch

    q = torch.empty(t.shape, dtype=torch.float8_e4m3fn)
    scale = torch.empty(t.shape[:-1], dtype=torch.float32)
    for e in range(t.shape[0]):
        x = t[e].float()
        s = (x.abs().amax(dim=-1) / FP8_MAX).clamp_min(SCALE_MIN)
        q[e] = (x / s[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        scale[e] = s
    return q, scale


def bytes_to_tensor(buf: bytearray, dtype: str, shape: list[int]) -> Any:
    import torch

    tdt = getattr(torch, ST_DTYPES[dtype][1])
    if len(buf) == 0:
        return torch.empty(shape, dtype=tdt)
    return torch.frombuffer(buf, dtype=tdt).reshape(shape)


def planned_layout(info: dict[str, dict[str, Any]], experts_dtype: str) -> dict[str, tuple[str, list[int]]]:
    out: dict[str, tuple[str, list[int]]] = {}
    for k, m in info.items():
        if experts_dtype == "fp8" and is_expert(k, m["shape"]):
            out[k] = ("F8_E4M3", m["shape"])
            out[k + "_scale"] = ("F32", m["shape"][:-1])
        else:
            out[k] = (m["dtype"], m["shape"])
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def extract(args: argparse.Namespace) -> int:
    src = Source(args.src)
    dst = Path(args.dst)
    log(f"source: {args.src}")
    info, _ = collect(src)

    non_mtp = [k for k in info if not k.startswith("mtp.")]
    layout = planned_layout(info, args.experts_dtype)
    src_total = sum(m["nbytes"] for m in info.values())
    out_total = sum(nbytes_of(d, s) for d, s in layout.values())
    log(f"selected {len(info)} tensors from {len(sorted({m['shard'] for m in info.values()}))} shard(s), "
        f"{src_total / 2**20:.1f} MiB source")
    for k, m in info.items():
        tag = " [experts->fp8]" if args.experts_dtype == "fp8" and is_expert(k, m["shape"]) else ""
        log(f"  {k:70s} {m['dtype']:6s} {str(m['shape']):22s} {m['nbytes']:>12,d}  {m['shard']}{tag}")
    if non_mtp:
        log(f"note: {len(non_mtp)} selected key(s) outside 'mtp.': {non_mtp}")
    log(f"output: {len(layout)} tensors, {out_total / 2**20:.1f} MiB payload (experts_dtype={args.experts_dtype})")

    if args.dry_run:
        log("dry run: nothing written")
        return 0

    if not dst.is_dir():
        raise SystemExit(f"error: destination directory not found: {dst}")

    import torch
    from safetensors.torch import save_file

    tensors: dict[str, Any] = {}
    by_shard: dict[str, list[str]] = {}
    for k, m in info.items():
        by_shard.setdefault(m["shard"], []).append(k)
    t0 = time.time()
    for shard, keys in sorted(by_shard.items()):
        keys = sorted(keys, key=lambda k: info[k]["offset"])
        log(f"reading {len(keys)} tensor(s) from {shard} "
            f"({sum(info[k]['nbytes'] for k in keys) / 2**20:.1f} MiB)")
        bufs = src.read_ranges(shard, [(info[k]["offset"], info[k]["nbytes"]) for k in keys])
        for k, buf in zip(keys, bufs):
            m = info[k]
            t = bytes_to_tensor(buf, m["dtype"], m["shape"])
            if args.experts_dtype == "fp8" and is_expert(k, m["shape"]):
                log(f"  quantising {k} {m['shape']} -> fp8_e4m3fn + rowwise scales")
                q, s = quantize_fp8_rows(t)
                tensors[k] = q
                tensors[k + "_scale"] = s
                del t
            else:
                tensors[k] = t.clone()
            del buf
        del bufs
    log(f"read+convert done in {time.time() - t0:.1f}s")

    metadata = {
        "format": FORMAT,
        "experts_dtype": "fp8_e4m3fn" if args.experts_dtype == "fp8" else "bf16",
        "source": args.src,
    }
    if args.experts_dtype == "fp8":
        metadata["experts_scale"] = "rowwise absmax/448 over last dim, float32 '<key>_scale'; dequant=fp8.float()*scale[...,None]"

    out_path = dst / OUT_NAME
    tmp_path = dst / (OUT_NAME + f".tmp-{os.getpid()}")
    try:
        save_file(tensors, str(tmp_path), metadata=metadata)
        with open(tmp_path, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    size = out_path.stat().st_size
    digest = sha256_file(out_path)
    log(f"wrote {out_path} ({size:,d} bytes) sha256={digest}")

    manifest = {
        "format": FORMAT,
        "source": args.src,
        "experts_dtype": metadata["experts_dtype"],
        "file": OUT_NAME,
        "sha256": digest,
        "total_bytes": size,
        "payload_bytes": out_total,
        "num_tensors": len(tensors),
        "tensors": {
            k: {"dtype": d, "shape": s, **({"source_dtype": info[k]["dtype"]} if k in info and info[k]["dtype"] != d else {})}
            for k, (d, s) in sorted(layout.items())
        },
        "created_unix": int(time.time()),
    }
    atomic_write_bytes(dst / MANIFEST_NAME, (json.dumps(manifest, indent=2) + "\n").encode())
    log(f"wrote {dst / MANIFEST_NAME}")
    del tensors

    if args.verify:
        return verify(src, info, out_path, layout, args.experts_dtype)
    return 0


def verify(src: Source, info: dict[str, dict[str, Any]], out_path: Path,
           layout: dict[str, tuple[str, list[int]]], experts_dtype: str) -> int:
    """Reopen output on CPU: check keys/dtypes/shapes, exact non-expert bytes for a few small
    tensors, and an fp8 dequant spot-check of expert rows against the source."""
    import torch
    from safetensors import safe_open

    ok = True
    with safe_open(str(out_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        md = f.metadata()
        if keys != set(layout):
            log(f"verify FAIL: key mismatch missing={sorted(set(layout) - keys)} extra={sorted(keys - set(layout))}")
            ok = False
        if md.get("format") != FORMAT:
            log(f"verify FAIL: metadata format {md.get('format')!r}")
            ok = False
        for k in sorted(keys & set(layout)):
            sl = f.get_slice(k)
            dt, shape = sl.get_dtype(), list(sl.get_shape())
            if dt != layout[k][0] or shape != layout[k][1]:
                log(f"verify FAIL: {k} is {dt}{shape}, expected {layout[k][0]}{layout[k][1]}")
                ok = False

        # exact byte check for the non-expert tensors from one shard (small).
        small = sorted((k for k, m in info.items() if not is_expert(k, m["shape"])),
                       key=lambda k: info[k]["nbytes"])[:6]
        by_shard: dict[str, list[str]] = {}
        for k in small:
            by_shard.setdefault(info[k]["shard"], []).append(k)
        for shard, ks in by_shard.items():
            bufs = src.read_ranges(shard, [(info[k]["offset"], info[k]["nbytes"]) for k in ks])
            for k, buf in zip(ks, bufs):
                ref = bytes_to_tensor(buf, info[k]["dtype"], info[k]["shape"])
                got = f.get_tensor(k)
                same = torch.equal(ref.view(torch.uint8) if ref.dtype != torch.bool else ref,
                                   got.view(torch.uint8) if got.dtype != torch.bool else got)
                log(f"  exact {k}: {'ok' if same else 'MISMATCH'}")
                ok &= same

        # expert dequant spot-check vs source rows.
        for k, m in info.items():
            if not is_expert(k, m["shape"]):
                continue
            E, R, C = m["shape"]
            itemsize = ST_DTYPES[m["dtype"]][0]
            picks = [(0, 0), (E // 2, R // 3), (E - 1, R - 1)]
            ranges = [(m["offset"] + (e * R + r) * C * itemsize, C * itemsize) for e, r in picks]
            bufs = src.read_ranges(m["shard"], ranges)
            sl = f.get_slice(k)
            for (e, r), buf in zip(picks, bufs):
                ref = bytes_to_tensor(buf, m["dtype"], [C]).float()
                if experts_dtype == "fp8":
                    q = sl[e:e + 1, r:r + 1, :].reshape(C)
                    s = f.get_slice(k + "_scale")[e:e + 1, r:r + 1].reshape(())
                    deq = q.float() * s
                else:
                    deq = sl[e:e + 1, r:r + 1, :].reshape(C).float()
                amax = ref.abs().max().clamp_min(1e-30)
                err = (deq - ref).abs()
                rel_amax = (err.max() / amax).item()
                rel_l2 = (err.norm() / ref.norm().clamp_min(1e-30)).item()
                big = ref.abs() >= amax / 16  # elements well inside fp8 normal range
                rel_elem = (err[big] / ref.abs()[big]).max().item() if big.any() else 0.0
                good = rel_elem < 0.07 and rel_l2 < 0.07
                ok &= good
                log(f"  dequant {k}[{e},{r},:]: max_rel_elem(|x|>=amax/16)={rel_elem:.4f} "
                    f"rel_l2={rel_l2:.4f} max_err/amax={rel_amax:.4f} {'ok' if good else 'FAIL'}")
    log(f"verify: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="local HF dir or ssh://host/abs/path")
    ap.add_argument("--dst", required=True, help="compressed model dir to receive mtp_head.safetensors")
    ap.add_argument("--experts-dtype", choices=("fp8", "bf16"), default="fp8")
    ap.add_argument("--dry-run", action="store_true", help="list selected tensors; write nothing")
    ap.add_argument("--verify", action="store_true", help="reopen output and spot-check against source")
    args = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    return extract(args)


if __name__ == "__main__":
    sys.exit(main())
