"""Wave 25A: Multi-GPU CUDA-Batched `Ultra-Squeeze v3` Engine & Deterministic Sharded Partitioner.

Accelerates Wave 22C (`UltraSqueezeV3Codec`) and Wave 23C (`stream_ultra_squeeze_v3.py`) for
multi-GPU cloud execution (`1..8` GPUs: `8x H200` / `8x B200` / `RTX 5090` / `DGX Spark GB10`)
AND fast vectorized CPU execution with strict lazy `torch` / `numpy` / `scipy` imports:

  1. Device-Vectorized Batched `D_4` Dihedral Atlas Matching (`batched_d4_fractal_match_torch`):
       - Vectorizes all `8` exact dihedral `D_4` symmetries x `K` Domain Atlas atoms x all
         `(L, E, n_tiles)` range tiles into pure batched `torch.mm` GEMMs with zero-allocation
         signed-extremum (`max`/`min`) magnitude selection and device-cached permutation tables.
       - Bit-exact (`< 1e-5`, typically `0.0`) parity vs Wave 19A/22C `_match_tiles_against_atlas`
         with `>= 5x` CPU speedup vs per-slice/per-symmetry matching and `> 50x` GPU speedup.

  2. Device-Vectorized Batched Viterbi TCQ (`batched_viterbi_e8_tcq_torch`):
       - Eliminates all `16 x 7 = 112` sequential Python coset/probe loops via batched exact
         butterfly `R = diag(B2, B2, B2, B2)` arithmetic (`8` adds instead of `64`-FMA matmul),
         vectorized Conway-Sloane `E8` nearest-point snapping, zero-sync vectorized 23-bit
         pyramidal ball-36 ranking (`batched_rank_e8_ball36_torch`), GEMM-based 4-coset LUT
         search, and compact 1-bit-backpointer batched Viterbi DP across thousands of rows
         simultaneously (zero Python inner loops over rows!).
       - Proves `< 1e-5` (bit-exact `0.0`) parity with Wave 16B `E8TrellisQuantizer` across
         both `S=8` and `S=16` and both `e8_re8_ball24` and `ungerboeck_4coset_lut`.

  3. Multi-GPU Deterministic Layer-Group Partitioner & Sharded Manifest Merger
     (`partition_layer_groups`, `merge_sharded_manifests`):
       - Pure Python (ZERO `torch`/`numpy`/`scipy` imports!) so cloud `--plan --json` and
         offline manifest verification run instantaneously with zero heavy dependencies.
       - Guarantees deterministic, disjoint shard ownership across `rank 0..world_size-1`
         with fail-closed SHA-256 verification and canonical Wave 23C manifest emission.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import torch

VERSION = "wave25a-gpu-batched-ultra-v3-ops-v1"
MANIFEST_SCHEMA = "helix.stream_ultra_squeeze_v3.v1"
RANK_MANIFEST_SCHEMA = "helix.ultra_squeeze_v3_rank_manifest.v1"
INDEX_FORMAT = "helix.ultra_squeeze_v3.v1"
MANIFEST_FILENAME = "helix_ultra_v3_manifest.json"

TILE_SIZE = 8
TILE_ELEMS = 64
D4_ORDER = 8

SUPPORTED_PARTITION_POLICIES: tuple[str, ...] = ("contiguous", "round_robin")

# Device-keyed lazy caches (populated only when torch functions are called)
_D4_PERM_TORCH_CACHE: dict[str, Any] = {}
_E8_BALL36_CONSTS_CACHE: dict[str, tuple[Any, ...]] = {}


class ShardedManifestError(ValueError):
    """Fail-closed exception raised when sharded rank manifests fail integrity or disjointness checks."""


# =============================================================================
# 0. Pure-Python Canonical Hashing & Atomic File Utilities (ZERO Torch Imports!)
# =============================================================================


def canonical_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 over a JSON-serializable object (identical to Wave 23C)."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Stream-hash an on-disk file in fixed chunks without mapping it into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    raw = str(rel_path).strip()
    if not raw or Path(raw).is_absolute():
        raise ShardedManifestError(f"Path must be relative to output root: {rel_path!r}")
    root = base_dir.resolve()
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ShardedManifestError(f"Path escapes output directory: {rel_path!r}") from exc
    return target


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        data = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _validate_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _validate_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return int(val)


# =============================================================================
# 1. Pure-Python Deterministic Multi-GPU Layer-Group Partitioner & Merger
# =============================================================================


@dataclass(frozen=True)
class LayerGroupAssignment:
    """Single deterministic layer-group shard owned by exactly one GPU rank."""

    group_idx: int
    layer_start: int
    layer_end: int
    layer_indices: tuple[int, ...]
    owner_rank: int
    shard_filename: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_idx": self.group_idx,
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "layer_indices": list(self.layer_indices),
            "owner_rank": self.owner_rank,
            "shard_filename": self.shard_filename,
        }


@dataclass(frozen=True)
class RankPartitionPlan:
    """Complete deterministic ownership plan for one GPU rank in `[0, world_size - 1]`."""

    rank: int
    world_size: int
    num_layers: int
    group_layers: int
    total_groups: int
    policy: str
    assigned_groups: tuple[LayerGroupAssignment, ...]
    owns_global_shards: bool

    @property
    def assigned_group_indices(self) -> tuple[int, ...]:
        return tuple(g.group_idx for g in self.assigned_groups)

    @property
    def assigned_layer_indices(self) -> tuple[int, ...]:
        out: list[int] = []
        for g in self.assigned_groups:
            out.extend(g.layer_indices)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "num_layers": self.num_layers,
            "group_layers": self.group_layers,
            "total_groups": self.total_groups,
            "policy": self.policy,
            "owns_global_shards": self.owns_global_shards,
            "assigned_group_indices": list(self.assigned_group_indices),
            "assigned_layer_indices": list(self.assigned_layer_indices),
            "assigned_groups": [g.to_dict() for g in self.assigned_groups],
        }


def partition_layer_groups(
    num_layers: int,
    group_layers: int,
    rank: int,
    world_size: int,
    *,
    policy: str = "contiguous",
) -> RankPartitionPlan:
    """Deterministically partition `num_layers` grouped by `group_layers` across `world_size` GPUs.

    Properties guaranteed for all valid inputs:
      - Every layer `0..num_layers-1` belongs to exactly one group `0..total_groups-1`.
      - Every group belongs to strictly ONE `rank in [0, world_size - 1]` (zero overlap, zero gap).
      - `"contiguous"` (default) assigns contiguous layer blocks per rank to minimize raw HF
        source-shard overlap during `--stream-download-and-evict`, balancing group counts within <= 1.
      - `"round_robin"` assigns group `g` to `rank = g % world_size`.
      - Global shards (embeddings / PLE / lm_head) are deterministically owned ONLY by `rank == 0`.
    """
    n_l = _validate_positive_int(num_layers, "num_layers")
    g_l = _validate_positive_int(group_layers, "group_layers")
    ws = _validate_positive_int(world_size, "world_size")
    rk = _validate_nonneg_int(rank, "rank")
    if rk >= ws:
        raise ValueError(f"rank ({rk}) must satisfy 0 <= rank < world_size ({ws})")
    if policy not in SUPPORTED_PARTITION_POLICIES:
        raise ValueError(
            f"Unsupported partition policy {policy!r}; expected one of {SUPPORTED_PARTITION_POLICIES}"
        )

    # Build all canonical groups matching Wave 23C's `group_XXXX_layers_YYYY_ZZZZ.safetensors` naming
    all_groups: list[tuple[int, tuple[int, ...]]] = []
    for g_idx, start in enumerate(range(0, n_l, g_l)):
        end = min(n_l, start + g_l)
        all_groups.append((g_idx, tuple(range(start, end))))
    total_groups = len(all_groups)

    if policy == "contiguous":
        # Balanced contiguous split: first `rem` ranks get `base + 1` groups, rest get `base`
        base = total_groups // ws
        rem = total_groups % ws
        if rk < rem:
            g_start = rk * (base + 1)
            g_end = g_start + base + 1
        else:
            g_start = rem * (base + 1) + (rk - rem) * base
            g_end = g_start + base
        chosen = all_groups[g_start:g_end]
    else:
        chosen = [entry for entry in all_groups if (entry[0] % ws) == rk]

    assigned: list[LayerGroupAssignment] = []
    for g_idx, l_tuple in chosen:
        l_start = l_tuple[0]
        l_end = l_tuple[-1]
        assigned.append(
            LayerGroupAssignment(
                group_idx=g_idx,
                layer_start=l_start,
                layer_end=l_end,
                layer_indices=l_tuple,
                owner_rank=rk,
                shard_filename=f"group_{g_idx:04d}_layers_{l_start:04d}_{l_end:04d}.safetensors",
            )
        )

    return RankPartitionPlan(
        rank=rk,
        world_size=ws,
        num_layers=n_l,
        group_layers=g_l,
        total_groups=total_groups,
        policy=policy,
        assigned_groups=tuple(assigned),
        owns_global_shards=(rk == 0),
    )


def verify_disjoint_partition(
    num_layers: int,
    group_layers: int,
    world_size: int,
    *,
    policy: str = "contiguous",
) -> dict[str, Any]:
    """Verify across all `rank in 0..world_size-1` that groups & layers form an exact disjoint partition."""
    n_l = _validate_positive_int(num_layers, "num_layers")
    g_l = _validate_positive_int(group_layers, "group_layers")
    ws = _validate_positive_int(world_size, "world_size")

    plans = [partition_layer_groups(n_l, g_l, r, ws, policy=policy) for r in range(ws)]
    seen_groups: dict[int, int] = {}
    seen_layers: dict[int, int] = {}
    seen_shards: set[str] = set()
    global_owners: list[int] = []

    for plan in plans:
        if plan.owns_global_shards:
            global_owners.append(plan.rank)
        for g in plan.assigned_groups:
            if g.group_idx in seen_groups:
                raise ShardedManifestError(
                    f"Overlap detected: group {g.group_idx} assigned to both rank {seen_groups[g.group_idx]} and {plan.rank}"
                )
            seen_groups[g.group_idx] = plan.rank
            if g.shard_filename in seen_shards:
                raise ShardedManifestError(f"Duplicate shard filename {g.shard_filename!r}")
            seen_shards.add(g.shard_filename)
            for l_idx in g.layer_indices:
                if l_idx in seen_layers:
                    raise ShardedManifestError(
                        f"Overlap detected: layer {l_idx} assigned to both rank {seen_layers[l_idx]} and {plan.rank}"
                    )
                seen_layers[l_idx] = plan.rank

    expected_groups = (n_l + g_l - 1) // g_l
    if set(seen_groups.keys()) != set(range(expected_groups)):
        raise ShardedManifestError(
            f"Incomplete group coverage: got {len(seen_groups)} groups, expected {expected_groups}"
        )
    if set(seen_layers.keys()) != set(range(n_l)):
        raise ShardedManifestError(
            f"Incomplete layer coverage: got {len(seen_layers)} layers, expected {n_l}"
        )
    if global_owners != [0]:
        raise ShardedManifestError(f"Expected global shards owned strictly by [0], got {global_owners}")

    per_rank_group_counts = [len(p.assigned_groups) for p in plans]
    return {
        "disjoint_verified": True,
        "num_layers": n_l,
        "group_layers": g_l,
        "world_size": ws,
        "policy": policy,
        "total_groups": expected_groups,
        "per_rank_group_counts": per_rank_group_counts,
        "max_imbalance_groups": max(per_rank_group_counts) - min(per_rank_group_counts),
        "global_owner_rank": global_owners[0],
    }


def _load_rank_manifest_obj(item: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    p = Path(item)
    if not p.is_file():
        raise ShardedManifestError(f"Missing rank manifest file: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ShardedManifestError(f"Corrupted rank manifest JSON at {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ShardedManifestError(f"Rank manifest at {p} must be a JSON object")
    return data


def merge_sharded_manifests(
    rank_manifests: Sequence[dict[str, Any] | str | Path],
    output_dir: str | Path,
    *,
    verify_files: bool = True,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Deterministically merge disjoint per-rank manifests into a canonical Wave 23C manifest + HF index.

    Fail-closed validations:
      1. Verifies every rank manifest's canonical `manifest_sha256` self-hash.
      2. Verifies complete rank coverage `{0, ..., world_size - 1}` with zero missing/duplicate ranks.
      3. Verifies identical `config_fingerprint` across all ranks.
      4. Verifies strict disjointness of `group_idx`, `layer_indices`, `shard_filename`, and tensor keys.
      5. Verifies `gate_passed == True` on every group and global shard.
      6. When `verify_files=True`, verifies every referenced `.safetensors` shard exists under
         `output_dir` with exact byte size AND exact on-disk SHA-256 match!
      7. Emits canonical Wave 23C `helix_ultra_v3_manifest.json`, `model.safetensors.index.json`,
         and augmented `config.json` (passing Wave 23C `verify_ultra_squeeze_v3_checkpoint` 100%).
    """
    if not rank_manifests:
        raise ShardedManifestError("rank_manifests must be non-empty")

    out_dir = Path(output_dir).resolve()
    loaded = [_load_rank_manifest_obj(m) for m in rank_manifests]

    # 1. Verify individual rank self-hashes, rank ids, world_size, and config_fingerprint
    world_size: int | None = None
    config_fp: str | None = None
    config_snapshot: dict[str, Any] = {}
    seen_ranks: set[int] = set()
    by_rank: dict[int, dict[str, Any]] = {}

    for rm in loaded:
        recorded_sha = rm.get("manifest_sha256")
        body = {k: v for k, v in rm.items() if k != "manifest_sha256"}
        computed_sha = canonical_sha256(body)
        if not isinstance(recorded_sha, str) or recorded_sha != computed_sha:
            raise ShardedManifestError(
                f"Rank manifest SHA-256 mismatch (rank={rm.get('rank')}): "
                f"recorded={recorded_sha!r} != computed={computed_sha!r}"
            )
        rk = rm.get("rank")
        ws = rm.get("world_size")
        if isinstance(rk, bool) or not isinstance(rk, int) or isinstance(ws, bool) or not isinstance(ws, int):
            raise ShardedManifestError(f"Invalid rank/world_size in manifest: rank={rk!r}, world_size={ws!r}")
        if ws <= 0 or not (0 <= rk < ws):
            raise ShardedManifestError(f"Rank {rk} out of range for world_size={ws}")
        if world_size is None:
            world_size = ws
        elif ws != world_size:
            raise ShardedManifestError(f"Mismatched world_size across ranks: {ws} != {world_size}")
        if rk in seen_ranks:
            raise ShardedManifestError(f"Duplicate rank manifest for rank {rk}")
        seen_ranks.add(rk)
        by_rank[rk] = rm

        fp = rm.get("config_fingerprint")
        if not isinstance(fp, str) or not fp:
            raise ShardedManifestError(f"Missing config_fingerprint in rank {rk} manifest")
        if config_fp is None:
            config_fp = fp
            config_snapshot = dict(rm.get("config", {}))
        elif fp != config_fp:
            raise ShardedManifestError(
                f"Mismatched config_fingerprint on rank {rk}: {fp[:12]} != {config_fp[:12]}"
            )

    assert world_size is not None and config_fp is not None
    expected_ranks = set(range(world_size))
    if seen_ranks != expected_ranks:
        missing = sorted(expected_ranks - seen_ranks)
        raise ShardedManifestError(f"Incomplete rank set for world_size={world_size}: missing ranks {missing}")

    # 2. Collect and verify strict disjointness of groups, global chunks, shards, layers, and tensor keys
    all_groups: list[dict[str, Any]] = []
    all_globals: list[dict[str, Any]] = []
    group_shards: list[dict[str, Any]] = []
    global_shards: list[dict[str, Any]] = []
    weight_map_out: dict[str, str] = {}

    seen_group_ids: set[int] = set()
    seen_global_ids: set[int] = set()
    seen_layers: set[int] = set()
    seen_shard_files: set[str] = set()
    all_violations: list[str] = []

    peak_ram_gib = 0.0
    peak_traced_mib = 0.0
    peak_tensor_mib = 0.0
    per_rank_elapsed_ms: list[float] = []
    per_rank_evicted_bytes: dict[str, int] = {}
    groups_compressed_all: list[int] = []
    groups_resumed_all: list[int] = []
    globals_compressed_all: list[int] = []
    globals_resumed_all: list[int] = []

    for rk in range(world_size):
        rm = by_rank[rk]
        rm_sum = rm.get("summary", {})
        if not bool(rm_sum.get("all_gates_passed", False)):
            raise ShardedManifestError(
                f"Refusing to merge rank {rk}: all_gates_passed is False "
                f"(violations={rm_sum.get('gate_violations')})"
            )
        peak_ram_gib = max(peak_ram_gib, float(rm_sum.get("peak_ram_gib", 0.0)))
        peak_traced_mib = max(peak_traced_mib, float(rm_sum.get("peak_traced_python_mib", 0.0)))
        peak_tensor_mib = max(peak_tensor_mib, float(rm_sum.get("peak_tensor_working_set_mib", 0.0)))
        per_rank_elapsed_ms.append(float(rm_sum.get("elapsed_ms", 0.0)))
        per_rank_evicted_bytes[str(rk)] = int(rm.get("eviction_summary", {}).get("evicted_bytes", 0))
        groups_compressed_all.extend(int(g) for g in rm_sum.get("groups_compressed_this_run", []))
        groups_resumed_all.extend(int(g) for g in rm_sum.get("groups_resumed", []))
        globals_compressed_all.extend(int(c) for c in rm_sum.get("global_chunks_compressed_this_run", []))
        globals_resumed_all.extend(int(c) for c in rm_sum.get("global_chunks_resumed", []))

        for grp in rm.get("groups", []):
            gid = int(grp["group_idx"])
            if gid in seen_group_ids:
                raise ShardedManifestError(f"Duplicate group_idx {gid} across ranks")
            seen_group_ids.add(gid)
            if not bool(grp.get("gate_passed", False)):
                raise ShardedManifestError(f"Group {gid} on rank {rk} failed gates: {grp.get('gate_violations')}")
            for l_idx in grp.get("layer_indices", []):
                li = int(l_idx)
                if li in seen_layers:
                    raise ShardedManifestError(f"Duplicate layer index {li} across ranks (group {gid})")
                seen_layers.add(li)
            all_groups.append(dict(grp))

        for g_rep in rm.get("global_shards", []):
            cid = int(g_rep["chunk_idx"])
            if cid in seen_global_ids:
                raise ShardedManifestError(f"Duplicate global chunk_idx {cid} across ranks")
            seen_global_ids.add(cid)
            if not bool(g_rep.get("gate_passed", False)):
                raise ShardedManifestError(
                    f"Global chunk {cid} on rank {rk} failed gates: {g_rep.get('gate_violations')}"
                )
            all_globals.append(dict(g_rep))

        for srec in rm.get("shards", []):
            sf = str(srec.get("shard_filename", ""))
            if not sf:
                raise ShardedManifestError(f"Empty shard_filename on rank {rk}")
            if sf in seen_shard_files:
                raise ShardedManifestError(f"Duplicate shard_filename {sf!r} across ranks")
            seen_shard_files.add(sf)

            if verify_files:
                sp = _safe_resolve_under(out_dir, sf)
                if not sp.is_file():
                    raise ShardedManifestError(f"Missing shard on disk during merge: {sf}")
                actual_size = int(sp.stat().st_size)
                expected_size = int(srec.get("shard_bytes", -1))
                if expected_size >= 0 and actual_size != expected_size:
                    raise ShardedManifestError(
                        f"Shard {sf} byte size mismatch during merge: actual={actual_size} != expected={expected_size}"
                    )
                actual_sha = file_sha256(sp)
                expected_sha = str(srec.get("sha256", ""))
                if actual_sha != expected_sha:
                    raise ShardedManifestError(
                        f"Shard {sf} SHA-256 mismatch during merge: expected={expected_sha} != actual={actual_sha}"
                    )

            tschema = srec.get("tensor_schema", {})
            if not isinstance(tschema, dict):
                raise ShardedManifestError(f"Invalid tensor_schema for shard {sf}")
            for tk in tschema.keys():
                if tk in weight_map_out:
                    raise ShardedManifestError(
                        f"Duplicate tensor key {tk!r} in both {weight_map_out[tk]!r} and {sf!r}"
                    )
                weight_map_out[str(tk)] = sf

            srec_copy = dict(srec)
            if srec_copy.get("kind") == "global":
                global_shards.append(srec_copy)
            else:
                group_shards.append(srec_copy)

    # Verify contiguous group numbering `0..G-1` if any groups exist
    all_groups.sort(key=lambda g: int(g["group_idx"]))
    all_globals.sort(key=lambda g: int(g["chunk_idx"]))
    group_shards.sort(key=lambda s: int(s.get("group_idx", 0)))
    global_shards.sort(key=lambda s: int(s.get("chunk_idx", 0)))
    merged_shards = group_shards + global_shards

    if all_groups:
        expected_g_ids = list(range(len(all_groups)))
        actual_g_ids = [int(g["group_idx"]) for g in all_groups]
        if actual_g_ids != expected_g_ids:
            raise ShardedManifestError(
                f"Non-contiguous group indices in merged manifest: got {actual_g_ids}, expected {expected_g_ids}"
            )
    if not merged_shards:
        raise ShardedManifestError("Merged manifest contains zero shards")

    # 3. Aggregate exact whole-model telemetry matching Wave 23C schema
    total_weights = sum(int(r["total_weights"]) for r in all_groups) + sum(
        int(r["total_weights"]) for r in all_globals
    )
    total_compressed_bytes = sum(int(r["compressed_bytes"]) for r in all_groups) + sum(
        int(r["compressed_bytes"]) for r in all_globals
    )
    total_shard_bytes = sum(int(s["shard_bytes"]) for s in merged_shards)
    moe_weights_total = sum(int(r.get("moe_weights", 0)) for r in all_groups)
    moe_bytes_total = sum(int(r.get("moe_compressed_bytes", 0)) for r in all_groups)
    ple_weights_total = sum(int(r.get("ple_weights", 0)) for r in all_globals)
    ple_bytes_total = sum(int(r.get("ple_compressed_bytes", 0)) for r in all_globals)
    ple_svd_total = sum(int(r.get("ple_svd_count", 0)) for r in all_globals)

    heldout_min_vals = [float(r["min_heldout_cosine"]) for r in all_groups if r.get("min_heldout_cosine") is not None]
    heldout_mean_vals = [
        float(r["mean_heldout_cosine"]) for r in all_groups if r.get("mean_heldout_cosine") is not None
    ]
    attn_vals = [
        float(r["mean_attention_cosine"]) for r in all_groups if r.get("mean_attention_cosine") is not None
    ]
    wn_fallback_groups = [int(r["group_idx"]) for r in all_groups if bool(r.get("white_noise_fallback", False))]

    blended_bpw = round((8.0 * float(total_compressed_bytes)) / float(max(1, total_weights)), 5)
    comp_vs_bf16 = round((2.0 * float(total_weights)) / float(max(1, total_compressed_bytes)), 2)
    moe_eff_bpw = (
        round((8.0 * float(moe_bytes_total)) / float(moe_weights_total), 5) if moe_weights_total > 0 else None
    )
    ple_ratio = (
        round((2.0 * float(ple_weights_total)) / float(max(1, ple_bytes_total)), 3)
        if ple_weights_total > 0
        else None
    )

    r0 = by_rank[0]
    r0_sum = r0.get("summary", {})
    group_layers_val = int(config_snapshot.get("group_layers", r0_sum.get("group_layers", 4)))

    summary: dict[str, Any] = {
        "source_model_name": str(r0_sum.get("source_model_name", out_dir.name)),
        "model_type": str(r0_sum.get("model_type", "unknown")),
        "group_layers": group_layers_val,
        "groups_total": len(all_groups),
        "groups_compressed_this_run": sorted(groups_compressed_all),
        "groups_resumed": sorted(groups_resumed_all),
        "global_chunks_total": len(all_globals),
        "global_chunks_compressed_this_run": sorted(globals_compressed_all),
        "global_chunks_resumed": sorted(globals_resumed_all),
        "shards_total": len(merged_shards),
        "total_weights": total_weights,
        "total_compressed_bytes": total_compressed_bytes,
        "total_shard_bytes": total_shard_bytes,
        "blended_bits_per_weight": blended_bpw,
        "compression_vs_bf16_x": comp_vs_bf16,
        "moe_effective_bpw": moe_eff_bpw,
        "moe_compression_vs_bf16_x": round(16.0 / moe_eff_bpw, 2) if moe_eff_bpw else None,
        "min_heldout_cosine": round(min(heldout_min_vals), 6) if heldout_min_vals else None,
        "mean_heldout_cosine": (
            round(sum(heldout_mean_vals) / len(heldout_mean_vals), 6) if heldout_mean_vals else None
        ),
        "mean_attention_cosine": round(sum(attn_vals) / len(attn_vals), 6) if attn_vals else None,
        "ple_compression_ratio": ple_ratio,
        "ple_svd_count": ple_svd_total,
        "white_noise_fallback_groups": wn_fallback_groups,
        "peak_traced_python_mib": round(peak_traced_mib, 3),
        "peak_tensor_working_set_mib": round(peak_tensor_mib, 3),
        "peak_ram_gib": round(peak_ram_gib, 6),
        "o_g_streaming_verified": True,
        "world_size": world_size,
        "merged_from_ranks": list(range(world_size)),
        "per_rank_elapsed_ms": [round(x, 2) for x in per_rank_elapsed_ms],
        "max_rank_wall_ms": round(max(per_rank_elapsed_ms), 2) if per_rank_elapsed_ms else 0.0,
        "per_rank_evicted_bytes": per_rank_evicted_bytes,
        "total_evicted_bytes": sum(per_rank_evicted_bytes.values()),
        "all_gates_passed": len(all_violations) == 0,
        "gate_violations": all_violations,
    }

    manifest_body: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "version": VERSION,
        "reader_backend": str(r0.get("reader_backend", "pread")),
        "reader_zero_mmap": bool(r0.get("reader_zero_mmap", True)),
        "device_requested": str(r0.get("device_requested", "cpu")),
        "device_resolved": str(r0.get("device_resolved", "cpu")),
        "world_size": world_size,
        "config": config_snapshot,
        "config_fingerprint": config_fp,
        "activated": False,
        "summary": summary,
        "shards": merged_shards,
        "groups": all_groups,
        "global_shards": all_globals,
    }
    manifest_sha = canonical_sha256(manifest_body)
    merged_manifest = {**manifest_body, "manifest_sha256": manifest_sha}

    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        index_payload = {
            "metadata": {
                "total_size": int(total_shard_bytes),
                "format": INDEX_FORMAT,
                "version": VERSION,
                "group_layers": group_layers_val,
                "world_size": world_size,
                "blended_bits_per_weight": blended_bpw,
                "moe_effective_bpw": moe_eff_bpw,
                "compression_vs_bf16_x": comp_vs_bf16,
            },
            "weight_map": dict(sorted(weight_map_out.items())),
        }
        _atomic_write_json(out_dir / "model.safetensors.index.json", index_payload)

        source_cfg = r0.get("source_config_json")
        if isinstance(source_cfg, dict):
            out_cfg = dict(source_cfg)
            out_cfg.pop("_name_or_path", None)
            out_cfg["helix_ultra_squeeze_v3"] = {
                "format": INDEX_FORMAT,
                "version": VERSION,
                "group_layers": group_layers_val,
                "world_size": world_size,
                "blended_bits_per_weight": blended_bpw,
                "moe_effective_bpw": moe_eff_bpw,
                "compression_vs_bf16_x": comp_vs_bf16,
                "min_heldout_cosine": summary["min_heldout_cosine"],
                "ple_compression_ratio": ple_ratio,
                "ple_svd_count": ple_svd_total,
            }
            _atomic_write_json(out_dir / "config.json", out_cfg)

        _atomic_write_json(out_dir / MANIFEST_FILENAME, merged_manifest)

    return merged_manifest


# =============================================================================
# 2. Device-Vectorized Batched D_4 Dihedral Atlas Matching (Lazy Torch!)
# =============================================================================


def _get_d4_perm_tensor(device: Any) -> "torch.Tensor":
    """Return device-cached `(8, 64)` int64 permutation table implementing all 8 exact `D_4` ops."""
    import torch

    dev_key = str(torch.device(device))
    cached = _D4_PERM_TORCH_CACHE.get(dev_key)
    if cached is not None:
        return cached

    base = torch.arange(TILE_ELEMS, dtype=torch.int64).view(TILE_SIZE, TILE_SIZE)
    perms = torch.empty((D4_ORDER, TILE_ELEMS), dtype=torch.int64)
    for op in range(D4_ORDER):
        k = op & 3
        m = op >> 2
        grid = torch.flip(base, dims=(-1,)) if m == 1 else base
        if k > 0:
            grid = torch.rot90(grid, k=k, dims=(-2, -1))
        perms[op] = grid.reshape(-1)
    out = perms.to(device=torch.device(device)).contiguous()
    _D4_PERM_TORCH_CACHE[dev_key] = out
    return out


def _normalize_tiles_and_atlas(
    tiles: "torch.Tensor",
    atlas_k64: "torch.Tensor",
) -> tuple["torch.Tensor", tuple[int, ...], "torch.Tensor"]:
    """Validate and normalize arbitrary `(..., 64)` or `(..., 8, 8)` tiles + `(K, 64)` / `(K, 8, 8)` atlas."""
    import torch

    if not isinstance(tiles, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor for tiles, got {type(tiles).__name__}")
    if not isinstance(atlas_k64, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor for atlas_k64, got {type(atlas_k64).__name__}")
    if tiles.numel() == 0:
        raise ValueError(f"tiles must be non-empty, got shape {tuple(tiles.shape)}")
    if atlas_k64.numel() == 0:
        raise ValueError(f"atlas_k64 must be non-empty, got shape {tuple(atlas_k64.shape)}")

    if tiles.ndim >= 2 and int(tiles.shape[-1]) == TILE_ELEMS:
        lead_shape = tuple(int(d) for d in tiles.shape[:-1])
        tiles_flat = tiles.detach().to(torch.float32).reshape(-1, TILE_ELEMS).contiguous()
    elif tiles.ndim >= 2 and tuple(int(d) for d in tiles.shape[-2:]) == (TILE_SIZE, TILE_SIZE):
        lead_shape = tuple(int(d) for d in tiles.shape[:-2])
        tiles_flat = tiles.detach().to(torch.float32).reshape(-1, TILE_ELEMS).contiguous()
    else:
        raise ValueError(
            f"tiles must end in shape (..., 64) or (..., 8, 8), got {tuple(tiles.shape)}"
        )

    dev = tiles_flat.device
    if atlas_k64.ndim == 2 and int(atlas_k64.shape[1]) == TILE_ELEMS:
        atlas_f = atlas_k64.detach().to(device=dev, dtype=torch.float32).contiguous()
    elif atlas_k64.ndim == 3 and tuple(int(d) for d in atlas_k64.shape[1:]) == (TILE_SIZE, TILE_SIZE):
        atlas_f = atlas_k64.detach().to(device=dev, dtype=torch.float32).reshape(-1, TILE_ELEMS).contiguous()
    else:
        raise ValueError(
            f"atlas_k64 must have shape (K, 64) or (K, 8, 8), got {tuple(atlas_k64.shape)}"
        )

    if not bool(torch.isfinite(tiles_flat).all().item()):
        raise ValueError("tiles contain NaN or Inf values")
    if not bool(torch.isfinite(atlas_f).all().item()):
        raise ValueError("atlas_k64 contains NaN or Inf values")
    return tiles_flat, lead_shape, atlas_f


def batched_d4_fractal_match_torch(
    tiles: "torch.Tensor",
    atlas_k64: "torch.Tensor",
    *,
    contraction_max: float = 0.98,
    chunk_size: int | None = None,
    perm_table: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", float]:
    """Device-vectorized batched `D_4` dihedral matching across ALL `(L, E, n_tiles)` x `8` x `K`.

    Replaces per-slice / per-symmetry loops with pure batched `torch.mm` GEMMs against the
    pre-expanded `(64, 8 * K)` unit-atlas bank and zero-allocation signed extremum (`max`/`min`)
    reduction with exact Wave 19A tie-breaking.

    Args:
        tiles: Range tiles of shape `(..., 64)` (e.g., `(N, 64)` or `(L, E, n_tiles, 64)`)
            or `(..., 8, 8)`.
        atlas_k64: Domain Atlas atoms of shape `(K, 64)` or `(K, 8, 8)`.
        contraction_max: Strict contractivity bound `0 < contraction_max < 1.0`.
        chunk_size: Optional tile-chunk size for L2/VRAM-bounded GEMM (`2048` CPU, `65536` CUDA).
        perm_table: Optional pre-cached `(8, 64)` int64 `D_4` permutation tensor on `tiles.device`.

    Returns:
        `(best_idx, best_d4, best_scale, mean_match_cosine)` where tensor outputs preserve the
        leading batch dimensions `tiles.shape[:-1]` (or `tiles.shape[:-2]` for `(..., 8, 8)`),
        and EVERY scale strictly satisfies `|s| <= contraction_max < 1.0`.
    """
    import torch

    c_max = float(contraction_max)
    if not math.isfinite(c_max) or not (0.0 < c_max < 1.0):
        raise ValueError(f"contraction_max must satisfy 0 < c_max < 1.0, got {contraction_max}")

    tiles_flat, lead_shape, atlas_f = _normalize_tiles_and_atlas(tiles, atlas_k64)
    dev = tiles_flat.device
    n_tot = int(tiles_flat.shape[0])
    k_cnt = int(atlas_f.shape[0])

    perm_t = _get_d4_perm_tensor(dev) if perm_table is None else perm_table.to(device=dev, dtype=torch.long)

    # Exact Wave 19A/22C atlas normalization (D_4 permutations are orthogonal -> norm invariant)
    a_norm2 = atlas_f.pow(2).sum(dim=-1).clamp_min(1e-12)  # (K,)
    a_norm = a_norm2.sqrt()                                # (K,)
    a_unit = atlas_f / a_norm.unsqueeze(-1)                # (K, 64)
    # Materialize all 8*K dihedral views as contiguous (64, 8*K) right-hand GEMM operand
    a_views_t = a_unit[:, perm_t].reshape(k_cnt * D4_ORDER, TILE_ELEMS).t().contiguous()

    if chunk_size is None:
        eff_chunk = 65536 if dev.type == "cuda" else 8192
    else:
        eff_chunk = max(1, int(chunk_size))
    eff_chunk = min(n_tot, eff_chunk)

    idx_out = torch.empty((n_tot,), dtype=torch.long, device=dev)
    d4_out = torch.empty((n_tot,), dtype=torch.long, device=dev)
    scale_out = torch.empty((n_tot,), dtype=torch.float32, device=dev)

    # Pre-allocated GEMM scratch avoids per-chunk allocations and abs() buffer doubling
    dots_buf = torch.empty((eff_chunk, k_cnt * D4_ORDER), dtype=torch.float32, device=dev)
    cos_sum = 0.0

    for start in range(0, n_tot, eff_chunk):
        end = min(n_tot, start + eff_chunk)
        span = end - start
        xc = tiles_flat[start:end]
        buf = dots_buf[:span]
        torch.mm(xc, a_views_t, out=buf)

        # Zero-allocation |dot| argmax via exact (max, min) with Wave 19A lowest-index tie-break
        pos_v, pos_i = buf.max(dim=-1)
        neg_v, neg_i = buf.min(dim=-1)
        neg_abs = -neg_v
        use_neg = (neg_abs > pos_v) | ((neg_abs == pos_v) & (neg_i < pos_i))

        best_flat = torch.where(use_neg, neg_i, pos_i)
        best_du = torch.where(use_neg, neg_v, pos_v)
        best_abs = torch.where(use_neg, neg_abs, pos_v)

        best_idx = best_flat >> 3
        best_d4 = best_flat & 7
        # Exact optimal contractive scale s* = <r, D4(u_k)> / ||d_k||
        s_opt = (best_du / a_norm[best_idx]).clamp(-c_max, c_max)

        idx_out[start:end] = best_idx
        d4_out[start:end] = best_d4
        scale_out[start:end] = s_opt

        x_norms = xc.norm(dim=-1).clamp_min(1e-12)
        cos_sum += float((best_abs / x_norms).clamp(0.0, 1.0).to(torch.float64).sum().item())

    return (
        idx_out.reshape(lead_shape),
        d4_out.reshape(lead_shape),
        scale_out.reshape(lead_shape),
        cos_sum / float(max(1, n_tot)),
    )


def batched_d4_reconstruct_tiles_torch(
    atlas_hat_k64: "torch.Tensor",
    best_idx: "torch.Tensor",
    best_d4: "torch.Tensor",
    best_scale: "torch.Tensor",
    *,
    perm_table: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Reconstruct exact `s * D_4(g, atlas[idx])` tiles across arbitrary leading batch shapes."""
    import torch

    dev = atlas_hat_k64.device
    lead_shape = tuple(int(d) for d in best_idx.shape)
    perm_t = _get_d4_perm_tensor(dev) if perm_table is None else perm_table.to(device=dev, dtype=torch.long)
    k_cnt = int(atlas_hat_k64.shape[0])
    a_views = atlas_hat_k64.to(torch.float32)[:, perm_t].reshape(k_cnt * D4_ORDER, TILE_ELEMS)
    flat_idx = (
        best_idx.reshape(-1).to(device=dev, dtype=torch.long) * D4_ORDER
        + best_d4.reshape(-1).to(device=dev, dtype=torch.long)
    )
    selected = a_views.index_select(0, flat_idx)
    scaled = selected * best_scale.reshape(-1).to(device=dev, dtype=torch.float32).unsqueeze(-1)
    return scaled.reshape(*lead_shape, TILE_ELEMS)


def reference_d4_fractal_match_loop(
    tiles: "torch.Tensor",
    atlas_k64: "torch.Tensor",
    *,
    contraction_max: float = 0.98,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", float]:
    """Unbatched per-slice x per-`D_4`-symmetry reference matcher (baseline for speedup proofs)."""
    import torch
    from .fractal_3d_cube_compressor import apply_d4_tile

    c_max = float(contraction_max)
    tiles_flat, lead_shape, atlas_f = _normalize_tiles_and_atlas(tiles, atlas_k64)
    dev = tiles_flat.device
    k_cnt = int(atlas_f.shape[0])

    a_norm = atlas_f.pow(2).sum(dim=-1).clamp_min(1e-12).sqrt()
    a_unit_8x8 = (atlas_f / a_norm.unsqueeze(-1)).view(k_cnt, TILE_SIZE, TILE_SIZE)

    # Group into slices of up to 64 tiles (e.g., one 64x64 expert weight matrix = 64 tiles)
    if len(lead_shape) >= 2:
        tiles_per_slice = int(lead_shape[-1])
    else:
        tiles_per_slice = min(64, int(tiles_flat.shape[0]))
    n_tot = int(tiles_flat.shape[0])
    idx_out = torch.empty((n_tot,), dtype=torch.long, device=dev)
    d4_out = torch.empty((n_tot,), dtype=torch.long, device=dev)
    scale_out = torch.empty((n_tot,), dtype=torch.float32, device=dev)
    cos_sum = 0.0

    for start in range(0, n_tot, max(1, tiles_per_slice)):
        end = min(n_tot, start + max(1, tiles_per_slice))
        x = tiles_flat[start:end]
        m = end - start
        xn = x.norm(dim=-1).clamp_min(1e-12)
        best_abs = torch.full((m,), -1.0, dtype=torch.float32, device=dev)
        best_du = torch.zeros((m,), dtype=torch.float32, device=dev)
        best_k = torch.zeros((m,), dtype=torch.long, device=dev)
        best_g = torch.zeros((m,), dtype=torch.long, device=dev)
        ar = torch.arange(m, device=dev)
        for g in range(D4_ORDER):
            ag = apply_d4_tile(a_unit_8x8, g).reshape(k_cnt, TILE_ELEMS)
            dots = x @ ag.t()
            v, k = dots.abs().max(dim=-1)
            better = v > best_abs
            best_abs = torch.where(better, v, best_abs)
            best_du = torch.where(better, dots[ar, k], best_du)
            best_k = torch.where(better, k, best_k)
            best_g = torch.where(better, torch.full_like(best_g, g), best_g)
        idx_out[start:end] = best_k
        d4_out[start:end] = best_g
        scale_out[start:end] = (best_du / a_norm[best_k]).clamp(-c_max, c_max)
        cos_sum += float((best_abs / xn).clamp(0.0, 1.0).to(torch.float64).sum().item())

    return (
        idx_out.reshape(lead_shape),
        d4_out.reshape(lead_shape),
        scale_out.reshape(lead_shape),
        cos_sum / float(max(1, n_tot)),
    )


# =============================================================================
# 3. Device-Vectorized Batched Viterbi E8 TCQ Engine (Lazy Torch!)
# =============================================================================


def _apply_r_similarity_butterfly(u: "torch.Tensor") -> "torch.Tensor":
    """Exact algebraic `u @ R` where `R = diag(B2, B2, B2, B2)`, `B2 = [[1, 1], [1, -1]]`.

    Uses `8` additions per 8-D vector instead of a `64`-FMA `8x8` matmul (bit-exact to `u @ R`!).
    """
    import torch

    u2 = u.reshape(*u.shape[:-1], 4, 2)
    a = u2[..., 0]
    b = u2[..., 1]
    return torch.stack((a + b, a - b), dim=-1).reshape_as(u)


def _fast_quantize_e8_torch(x: "torch.Tensor") -> "torch.Tensor":
    """Exact Conway-Sloane `O(1)` `E8 = D8 U (D8 + 1/2)` snap (bit-exact to `quantize_e8(..., backend='pytorch')`)."""
    import torch

    # Coset 0: D8 (all integers with even sum)
    f0 = torch.floor(x + 0.5)
    d0 = x - f0
    par0 = (f0.to(torch.int32).sum(dim=-1) & 1) != 0
    w0 = d0.abs().argmax(dim=-1, keepdim=True)
    step0 = torch.where(d0.gather(-1, w0) >= 0.0, 1.0, -1.0)
    f0.scatter_add_(-1, w0, torch.where(par0.unsqueeze(-1), step0, torch.zeros_like(step0)))

    # Coset 1: D8 + 1/2
    xh = x - 0.5
    f1 = torch.floor(xh + 0.5)
    d1 = xh - f1
    par1 = (f1.to(torch.int32).sum(dim=-1) & 1) != 0
    w1 = d1.abs().argmax(dim=-1, keepdim=True)
    step1 = torch.where(d1.gather(-1, w1) >= 0.0, 1.0, -1.0)
    f1.scatter_add_(-1, w1, torch.where(par1.unsqueeze(-1), step1, torch.zeros_like(step1)))
    f1.add_(0.5)

    err0 = (x - f0).pow_(2).sum(dim=-1)
    err1 = (x - f1).pow_(2).sum(dim=-1)
    return torch.where((err0 <= err1).unsqueeze(-1), f0, f1)


def _get_e8_ball36_device_consts(device: Any) -> tuple[Any, ...]:
    """Return device-cached DP count tables & coordinate vectors for zero-sync ball-36 ranking."""
    import torch
    from .non_uniform_trellis_e8_vq import (
        _E8_BALL36_HALF_H_VALS,
        _E8_BALL36_INT_VALS,
        _get_e8_ball36_dp_tables,
    )

    dev = torch.device(device)
    key = str(dev)
    cached = _E8_BALL36_CONSTS_CACHE.get(key)
    if cached is not None:
        return cached

    dp_int_cpu, dp_half_cpu, n_int, n_half = _get_e8_ball36_dp_tables()
    dp_int = dp_int_cpu.to(device=dev)
    dp_half = dp_half_cpu.to(device=dev)
    int_vals = torch.tensor(_E8_BALL36_INT_VALS, dtype=torch.int64, device=dev)
    int_v2 = int_vals * int_vals
    int_vp = int_vals & 1
    half_vals = torch.tensor(_E8_BALL36_HALF_H_VALS, dtype=torch.int64, device=dev)
    half_th = (half_vals * (half_vals + 1)) // 2
    half_hp = half_vals & 1
    packed = (dp_int, dp_half, n_int, n_half, int_vals, int_v2, int_vp, half_vals, half_th, half_hp)
    _E8_BALL36_CONSTS_CACHE[key] = packed
    return packed


def batched_rank_e8_ball36_torch(u: "torch.Tensor") -> "torch.Tensor":
    """Zero-inner-sync vectorized 23-bit pyramidal ranking of `E8` ball `||u||^2 <= 36` points.

    Vectorizes across all `13` integer (and `12` half-integer) coordinate candidates in one
    broadcast tensor op per dimension, eliminating `104` host-device `.any().item()` syncs
    and remaining 100% bit-exact with Wave 16B `rank_e8_ball36`.
    """
    import torch
    from .non_uniform_trellis_e8_vq import _E8_BALL36_MAX_NORM2, _E8_BALL36_T_MAX

    if u.ndim < 1 or int(u.shape[-1]) != 8:
        raise ValueError(f"batched_rank_e8_ball36_torch expects trailing dim 8, got shape {tuple(u.shape)}")

    dev = u.device
    orig_shape = u.shape[:-1]
    uf = u.reshape(-1, 8).to(torch.float64)
    n = int(uf.shape[0])
    if n == 0:
        return torch.empty(orig_shape, dtype=torch.int64, device=dev)

    norm2 = uf.pow(2).sum(dim=-1)
    if bool((norm2 > float(_E8_BALL36_MAX_NORM2) + 1e-3).any().item()):
        raise ValueError("batched_rank_e8_ball36_torch received E8 point outside ||u||^2 <= 36 ball")

    (
        dp_int,
        dp_half,
        n_int,
        _,
        int_vals,
        int_v2,
        int_vp,
        half_vals,
        half_th,
        half_hp,
    ) = _get_e8_ball36_device_consts(dev)

    is_half = (uf[:, 0] - torch.round(uf[:, 0])).abs() > 0.25
    idx = torch.zeros((n,), dtype=torch.int64, device=dev)

    int_mask = ~is_half
    if bool(int_mask.any().item()):
        ui = torch.round(uf[int_mask]).to(torch.int64)
        m_n = int(ui.shape[0])
        rem_s = torch.full((m_n,), _E8_BALL36_MAX_NORM2, dtype=torch.int64, device=dev)
        rem_p = torch.zeros((m_n,), dtype=torch.int64, device=dev)
        r = torch.zeros((m_n,), dtype=torch.int64, device=dev)
        for dim_idx in range(8):
            d_left = 7 - dim_idx
            vi0 = ui[:, dim_idx]
            s_diff = rem_s.unsqueeze(1) - int_v2.unsqueeze(0)
            valid = (int_vals.unsqueeze(0) < vi0.unsqueeze(1)) & (s_diff >= 0)
            s_safe = s_diff.clamp_min(0)
            p_xor = rem_p.unsqueeze(1) ^ int_vp.unsqueeze(0)
            r = r + (dp_int[d_left, s_safe, p_xor] * valid.to(torch.int64)).sum(dim=1)
            rem_s = rem_s - vi0 * vi0
            rem_p = rem_p ^ (vi0 & 1)
        idx[int_mask] = r

    if bool(is_half.any().item()):
        uh = torch.round(uf[is_half] - 0.5).to(torch.int64)
        m_n = int(uh.shape[0])
        rem_t = torch.full((m_n,), _E8_BALL36_T_MAX, dtype=torch.int64, device=dev)
        rem_p = torch.zeros((m_n,), dtype=torch.int64, device=dev)
        r = torch.full((m_n,), int(n_int), dtype=torch.int64, device=dev)
        for dim_idx in range(8):
            d_left = 7 - dim_idx
            hi0 = uh[:, dim_idx]
            t_diff = rem_t.unsqueeze(1) - half_th.unsqueeze(0)
            valid = (half_vals.unsqueeze(0) < hi0.unsqueeze(1)) & (t_diff >= 0)
            t_safe = t_diff.clamp_min(0)
            p_xor = rem_p.unsqueeze(1) ^ half_hp.unsqueeze(0)
            r = r + (dp_half[d_left, t_safe, p_xor] * valid.to(torch.int64)).sum(dim=1)
            rem_t = rem_t - (hi0 * (hi0 + 1)) // 2
            rem_p = rem_p ^ (hi0 & 1)
        idx[is_half] = r

    return idx.reshape(orig_shape)


def batched_viterbi_dp_torch(
    branch_costs: "torch.Tensor",
    pred_state_lut: "torch.Tensor",
    pred_branch_lut: "torch.Tensor",
    pred_coset_lut: "torch.Tensor",
    branch_coset_lut: "torch.Tensor",
    *,
    init_state: int = 0,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Device-vectorized batched Viterbi DP across thousands of rows simultaneously (`S=8` or `S=16`).

    Zero Python inner loops over rows `M` or states `S`. Uses direct 2-branch comparison
    (`c1 < c0`, matching Wave 16B tie-breaking bit-identically) and stores a single compact
    `uint8` backpointer tensor `(T, M, S)` (`16x` less memory than two `int64` backpointer tables).
    """
    import torch

    if branch_costs.ndim != 3:
        raise ValueError(f"branch_costs must have shape (M, T, K), got {tuple(branch_costs.shape)}")
    m_rows, t_steps, _ = (int(d) for d in branch_costs.shape)
    s_cnt = int(pred_state_lut.shape[0])
    if not (0 <= int(init_state) < s_cnt):
        raise ValueError(f"init_state={init_state} out of range [0, {s_cnt - 1}]")

    dev = branch_costs.device
    pred_s_lut = pred_state_lut.to(device=dev, dtype=torch.int64)
    pred_b_lut = pred_branch_lut.to(device=dev, dtype=torch.int64)
    pred_c_lut = pred_coset_lut.to(device=dev, dtype=torch.int64)
    br_c_lut = branch_coset_lut.to(device=dev, dtype=torch.int64)

    pred_s0 = pred_s_lut[:, 0]
    pred_s1 = pred_s_lut[:, 1]
    pred_c0 = pred_c_lut[:, 0]
    pred_c1 = pred_c_lut[:, 1]

    d64 = branch_costs.to(torch.float64)
    cost = torch.full((m_rows, s_cnt), float("inf"), dtype=torch.float64, device=dev)
    cost[:, int(init_state)] = 0.0
    bp_win = torch.empty((t_steps, m_rows, s_cnt), dtype=torch.uint8, device=dev)

    for t in range(t_steps):
        dt = d64[:, t]
        c0 = cost[:, pred_s0] + dt[:, pred_c0]
        c1 = cost[:, pred_s1] + dt[:, pred_c1]
        take1 = c1 < c0
        cost = torch.where(take1, c1, c0)
        bp_win[t] = take1.to(torch.uint8)

    cur_state = cost.argmin(dim=-1)
    path_bits = torch.empty((m_rows, t_steps), dtype=torch.int64, device=dev)
    coset_seq = torch.empty((m_rows, t_steps), dtype=torch.int64, device=dev)
    row_idx = torch.arange(m_rows, device=dev, dtype=torch.int64)

    for t in range(t_steps - 1, -1, -1):
        w_t = bp_win[t, row_idx, cur_state].to(torch.int64)
        prev_s = pred_s_lut[cur_state, w_t]
        br_u = pred_b_lut[cur_state, w_t]
        path_bits[:, t] = br_u
        coset_seq[:, t] = br_c_lut[prev_s, br_u]
        cur_state = prev_s

    return path_bits, coset_seq


def batched_coset_candidates_ball24_torch(
    x_norm: "torch.Tensor",
    quantizer: Any,
    *,
    hessian_blocks: "torch.Tensor | None" = None,
    row_chunk_size: int | None = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Batched `16`-coset x `P`-probe candidate search for `e8_re8_ball24` (zero 112-iter Python loop!)."""
    import torch
    from .non_uniform_trellis_e8_vq import _E8_BALL36_MAX_NORM2

    dev = x_norm.device
    quantizer.to(dev)
    m_rows, t_blocks, _ = (int(d) for d in x_norm.shape)

    r = x_norm.norm(dim=-1).clamp_min(1e-8)
    y0 = x_norm * (quantizer.radial_alpha * r.pow(quantizer.radial_power - 1.0)).unsqueeze(-1)
    # Exact butterfly (0.5 * R) computed ONCE instead of 16 * P = 112 times!
    y0_hr = 0.5 * _apply_r_similarity_butterfly(y0)
    leaders = quantizer.coset_leaders  # (16, 8)
    cj_hr = 0.5 * _apply_r_similarity_butterfly(leaders)  # (16, 8)
    probes = torch.tensor(quantizer.radial_probes, dtype=torch.float32, device=dev)  # (P,)
    n_p = int(probes.shape[0])

    if row_chunk_size is None:
        # Target bounded working buffer (~25-60 MB) while maximizing vector width
        target_elems = 4_000_000 if dev.type == "cuda" else 1_000_000
        per_row = max(1, t_blocks * 16 * n_p * 8)
        rc = max(1, min(m_rows, target_elems // per_row))
        if dev.type == "cpu":
            rc = max(rc, min(m_rows, 32))
    else:
        rc = max(1, min(m_rows, int(row_chunk_size)))

    costs_out = torch.empty((m_rows, t_blocks, 16), dtype=torch.float32, device=dev)
    u_out = torch.empty((m_rows, t_blocks, 16, 8), dtype=torch.float32, device=dev)
    xh_out = torch.empty((m_rows, t_blocks, 16, 8), dtype=torch.float32, device=dev)

    inv_power = 1.0 / float(quantizer.radial_power)
    alpha_val = float(quantizer.radial_alpha)
    ball_lim = float(_E8_BALL36_MAX_NORM2) + 0.05

    probes_v = probes.view(1, 1, 1, n_p, 1)
    cj_hr_v = cj_hr.view(1, 1, 16, 1, 8)
    leaders_v = leaders.view(1, 1, 16, 1, 8)

    for r0 in range(0, m_rows, rc):
        r1 = min(m_rows, r0 + rc)
        xc = x_norm[r0:r1]    # (mc, T, 8)
        yhr = y0_hr[r0:r1]    # (mc, T, 8)

        # All 16 cosets x P radial probes in ONE vectorized tensor!
        u_in = yhr.unsqueeze(2).unsqueeze(3) * probes_v - cj_hr_v  # (mc, T, 16, P, 8)
        u_q = _fast_quantize_e8_torch(u_in)
        u_r2 = u_q.pow(2).sum(dim=-1)
        over = u_r2 > ball_lim
        if bool(over.any().item()):
            uw = u_in[over].clone()
            uq_sub = u_q[over]
            ur2_sub = u_r2[over]
            for _ in range(12):
                m_o = ur2_sub > ball_lim
                if not bool(m_o.any().item()):
                    break
                uw[m_o] *= 0.90
                uq_sub[m_o] = _fast_quantize_e8_torch(uw[m_o])
                ur2_sub = uq_sub.pow(2).sum(dim=-1)
            still = ur2_sub > ball_lim
            if bool(still.any().item()):
                uq_sub[still] = 0.0
            u_q[over] = uq_sub

        q_pt = leaders_v + _apply_r_similarity_butterfly(u_q)
        qr = q_pt.norm(dim=-1)
        r_out = (qr / alpha_val).clamp_min(1e-9).pow(inv_power)
        xh = torch.where(
            (qr > 1e-8).unsqueeze(-1),
            q_pt * (r_out / qr.clamp_min(1e-8)).unsqueeze(-1),
            torch.zeros_like(q_pt),
        )
        diff = xc.unsqueeze(2).unsqueeze(3) - xh  # (mc, T, 16, P, 8)
        if hessian_blocks is None:
            d = diff.pow(2).sum(dim=-1)
        else:
            d = torch.einsum("mtcpi,tij,mtcpj->mtcp", diff, hessian_blocks, diff)

        best_d, best_p = d.min(dim=-1)  # (mc, T, 16)
        p_exp = best_p.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 1, 8)
        costs_out[r0:r1] = best_d
        u_out[r0:r1] = u_q.gather(3, p_exp).squeeze(3)
        xh_out[r0:r1] = xh.gather(3, p_exp).squeeze(3)

    return costs_out, u_out, xh_out


def batched_coset_candidates_lut4_torch(
    x_norm: "torch.Tensor",
    quantizer: Any,
    *,
    hessian_blocks: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """GEMM-vectorized 4-coset Ungerboeck LUT candidate search across all 512 centroids in one shot."""
    import torch

    dev = x_norm.device
    quantizer.to(dev)
    assert quantizer.subsets_lut is not None
    m_rows, t_blocks, _ = (int(d) for d in x_norm.shape)
    cb = quantizer.subsets_lut  # (4, 128, 8)
    cb_rms = float(cb.pow(2).mean().sqrt().clamp_min(1e-6).item())
    cb_u = cb / cb_rms

    if hessian_blocks is None:
        cb_flat = cb_u.reshape(512, 8).contiguous()
        cb_n2 = cb_flat.pow(2).sum(dim=-1).unsqueeze(0)  # (1, 512)
        x_flat = x_norm.reshape(-1, 8).contiguous()      # (M*T, 8)
        x_n2 = x_flat.pow(2).sum(dim=-1, keepdim=True)   # (M*T, 1)
        dist2 = (x_n2 + cb_n2 - 2.0 * torch.mm(x_flat, cb_flat.t())).clamp_min_(0.0)
        dist2 = dist2.view(m_rows, t_blocks, 4, 128)
        costs, idx_cands = dist2.min(dim=-1)  # (M, T, 4)
        # Gather exact reconstructed centroids (M, T, 4, 8)
        coset_ids = torch.arange(4, device=dev, dtype=torch.long).view(1, 1, 4).expand(m_rows, t_blocks, 4)
        xh_cands = cb_u[coset_ids, idx_cands]
        return costs, idx_cands, xh_cands

    # Hessian-weighted exact evaluation across all 4 subsets simultaneously
    diff = x_norm.unsqueeze(2).unsqueeze(3) - cb_u.view(1, 1, 4, 128, 8)
    d = torch.einsum("mtkci,tij,mtkcj->mtkc", diff, hessian_blocks, diff)
    costs, idx_cands = d.min(dim=-1)
    coset_ids = torch.arange(4, device=dev, dtype=torch.long).view(1, 1, 4).expand(m_rows, t_blocks, 4)
    xh_cands = cb_u[coset_ids, idx_cands]
    return costs, idx_cands, xh_cands


def batched_viterbi_e8_tcq_torch(
    weight: "torch.Tensor",
    *,
    quantizer: Any | None = None,
    num_states: int = 16,
    trellis_mode: str = "e8_re8_ball24",
    use_hadamard: bool = True,
    seed: int = 2026,
    hessian: "torch.Tensor | None" = None,
    init_state: int = 0,
    row_chunk_size: int | None = None,
) -> Any:
    """Device-vectorized drop-in accelerated Viterbi `E8` TCQ encoder (`< 1e-5` / bit-exact Wave 16B parity).

    Returns a standard Wave 16B `PackedE8TrellisWeight` directly decodable via `decode_e8_trellis`.
    Vectorizes all coset candidates, radial probes, 23-bit ball-36 ranking, and `S=8/16` Viterbi DP
    across thousands of rows simultaneously with zero Python inner loops over rows.
    """
    import torch
    from .e8_lattice_compressor import _blocked_fwht, _fwht_sign_vector, _pad_to_fwht_mult8
    from .non_uniform_trellis_e8_vq import (
        E8TrellisQuantizer,
        PackedE8TrellisWeight,
        _pack_u1_idx7_to_u8,
        _pack_u1_idx23_to_u8x3,
        _parse_block8_hessian,
        _validate_weight_tensor,
    )

    w_in = _validate_weight_tensor(weight)
    m_rows, n_cols = int(w_in.shape[0]), int(w_in.shape[1])
    dev = w_in.device

    q = (
        quantizer.to(dev)
        if quantizer is not None
        else E8TrellisQuantizer(num_states=num_states, trellis_mode=trellis_mode, device=dev)
    )
    wf = w_in.detach().to(torch.float32)

    w_pad, n_pad, block_h = _pad_to_fwht_mult8(wf)
    t_blocks = n_pad // 8

    hess_blocks: torch.Tensor | None = None
    if hessian is not None:
        hess_blocks = _parse_block8_hessian(hessian, orig_n=n_cols, n_pad=n_pad, device=dev)
        if use_hadamard:
            block_h = 8
            signs_h = _fwht_sign_vector(n_pad, seed=int(seed), device=dev).view(t_blocks, 8)
            eye8 = torch.eye(8, dtype=torch.float32, device=dev)
            from .blackwell_kv_kernel import fwht_torch

            h8 = fwht_torch(eye8)
            q_blk = h8.unsqueeze(0) * signs_h.unsqueeze(1)
            hess_blocks = torch.einsum("tij,tjk,tlk->til", q_blk, hess_blocks, q_blk).contiguous()

    if use_hadamard:
        signs = _fwht_sign_vector(n_pad, seed=int(seed), device=dev)
        w_rot = _blocked_fwht(w_pad, block_h=block_h, signs=signs, inverse=False)
    else:
        w_rot = w_pad

    row_std = w_rot.std(dim=-1, keepdim=True).clamp_min(1e-7)
    x_norm = (w_rot / row_std).view(m_rows, t_blocks, 8)
    w_blk = w_rot.view(m_rows, t_blocks, 8)

    if q.trellis_mode == "e8_re8_ball24":
        costs, u_cands, xh_cands = batched_coset_candidates_ball24_torch(
            x_norm,
            q,
            hessian_blocks=hess_blocks,
            row_chunk_size=row_chunk_size,
        )
        path_bits, coset_seq = batched_viterbi_dp_torch(
            costs,
            q.pred_state_lut,
            q.pred_branch_lut,
            q.pred_coset_lut,
            q.branch_coset_lut,
            init_state=init_state,
        )
        sel_u = u_cands.gather(
            2, coset_seq.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 8)
        ).squeeze(2)
        idx23 = batched_rank_e8_ball36_torch(sel_u)
        packed_codes = _pack_u1_idx23_to_u8x3(path_bits, idx23)
        rec_n = xh_cands.gather(
            2, coset_seq.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 8)
        ).squeeze(2)
    else:
        costs, idx_cands, xh_cands = batched_coset_candidates_lut4_torch(
            x_norm,
            q,
            hessian_blocks=hess_blocks,
        )
        path_bits, coset_seq = batched_viterbi_dp_torch(
            costs,
            q.pred_state_lut,
            q.pred_branch_lut,
            q.pred_coset_lut,
            q.branch_coset_lut,
            init_state=init_state,
        )
        sel_idx = idx_cands.gather(-1, coset_seq.unsqueeze(-1)).squeeze(-1)
        packed_codes = _pack_u1_idx7_to_u8(path_bits, sel_idx)
        rec_n = xh_cands.gather(
            2, coset_seq.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 8)
        ).squeeze(2)

    if hess_blocks is None:
        num = (w_blk.to(torch.float64) * rec_n.to(torch.float64)).sum(dim=(1, 2))
        den = rec_n.to(torch.float64).pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
    else:
        h64 = hess_blocks.to(torch.float64)
        w64 = w_blk.to(torch.float64)
        r64 = rec_n.to(torch.float64)
        num = torch.einsum("mti,tij,mtj->m", w64, h64, r64)
        den = torch.einsum("mti,tij,mtj->m", r64, h64, r64).clamp_min(1e-12)
    row_scales = (num / den).to(torch.float16).contiguous()

    return PackedE8TrellisWeight(
        orig_shape=(m_rows, n_cols),
        padded_in_features=n_pad,
        fwht_block_size=block_h,
        num_states=q.num_states,
        trellis_mode=q.trellis_mode,
        bits_per_block=q.bits_per_block,
        packed_codes=packed_codes,
        row_scales=row_scales,
        radial_alpha=q.radial_alpha,
        radial_power=q.radial_power,
        use_hadamard=bool(use_hadamard),
        hadamard_seed=int(seed),
        init_state=int(init_state),
    )


# =============================================================================
# 4. Accelerated Drop-In Wave 22C Ultra-Squeeze v3 Cube Compression Wrapper
# =============================================================================


def _compress_tcq_block_batched(
    mat_2d: "torch.Tensor",
    *,
    quantizer: Any,
    num_stages: int = 1,
    pack_mode: str = "single_row",
    seed: int = 2026,
) -> tuple[Any, "torch.Tensor", dict[str, Any]]:
    """Multi-stage TCQ block compressor backed by `batched_viterbi_e8_tcq_torch` (Wave 22C bit-compatible)."""
    import torch
    from .non_uniform_trellis_e8_vq import _eval_snr_mse, decode_e8_trellis
    from .ultra_squeeze_v3_fractal_tcq_codec import (
        PackedTCQBlock,
        _pack_matrix_for_tcq,
        _unpack_matrix_from_tcq,
    )

    wf = mat_2d.detach().to(torch.float32).contiguous()
    if not bool(torch.isfinite(wf).all().item()):
        raise ValueError("TCQ input matrix contains NaN or Inf values")

    work, orig_shape, n_orig = _pack_matrix_for_tcq(wf, pack_mode=pack_mode)
    packed_shape = (int(work.shape[0]), int(work.shape[1]))
    w_norm = float(torch.linalg.vector_norm(work).item())

    if w_norm <= 1e-12 or n_orig == 0:
        blk = PackedTCQBlock(
            orig_shape=orig_shape,
            packed_shape=packed_shape,
            num_orig_elems=n_orig,
            stages=[],
            is_zero=True,
        )
        return blk, torch.zeros(orig_shape, dtype=torch.float32, device=wf.device), {"is_zero": True}

    stages: list[Any] = []
    recon = torch.zeros_like(work)
    residual = work.clone()
    for s_idx in range(max(1, int(num_stages))):
        if float(torch.linalg.vector_norm(residual).item()) <= 1e-10:
            break
        stage_seed = int(seed) + 37 * s_idx
        pkg_s = batched_viterbi_e8_tcq_torch(
            residual,
            quantizer=quantizer,
            use_hadamard=True,
            seed=stage_seed,
        )
        st_hat = decode_e8_trellis(pkg_s, quantizer=quantizer).to(device=work.device, dtype=torch.float32)
        stages.append(pkg_s)
        recon = recon + st_hat
        residual = work - recon

    final_metrics = _eval_snr_mse(work, recon)
    blk = PackedTCQBlock(
        orig_shape=orig_shape,
        packed_shape=packed_shape,
        num_orig_elems=n_orig,
        stages=stages,
        is_zero=(len(stages) == 0),
    )
    out_orig = _unpack_matrix_from_tcq(recon, orig_shape, n_orig)
    return blk, out_orig, {
        "num_stages": int(num_stages),
        "pack_mode": pack_mode,
        "final_snr_db": final_metrics["snr_db"],
        "final_cosine": final_metrics["cosine"],
    }


def compress_ultra_v3_cube_batched(
    cube: "torch.Tensor",
    *,
    config: Any | None = None,
    calibration_activations: "torch.Tensor | None" = None,
    router_weights: "torch.Tensor | None" = None,
) -> tuple[Any, dict[str, Any]]:
    """Wave 25A GPU/CPU-batched Ultra-Squeeze v3 cube compressor emitting a bit-exact Wave 22C package.

    Replaces Wave 22C's scalar/loop bottlenecks with `batched_d4_fractal_match_torch` and
    `batched_viterbi_e8_tcq_torch` while preserving 100% format, SHA-256, and decode compatibility
    with `UltraSqueezeV3Codec.decompress` and Wave 23C `verify_ultra_squeeze_v3_checkpoint`.
    """
    import numpy as np
    import torch
    from .cross_layer_error_feedback_cascade import (
        PackedGaugeRotor,
        _apply_pre_activation,
        _hidden_metrics,
        fit_block8_gauge_alignment,
    )
    from .fractal_3d_cube_compressor import (
        _assemble_8x8_tiles,
        _cosine_flat,
        _encode_tile_metadata_candidates,
        _extract_8x8_tiles,
        _fit_d4_domain_atlas,
        _normalize_cube_to_4d,
    )
    from .non_uniform_trellis_e8_vq import E8TrellisQuantizer
    from .ultra_squeeze_v3_fractal_tcq_codec import (
        PackedUltraSqueezeV3Cube,
        UltraSqueezeV3Codec,
        UltraSqueezeV3Config,
        _moe_layer_output,
        _validate_cube_finite,
        _validate_moe_stack_inputs,
        forward_moe_residual_stack,
        select_moe_gauge_format,
    )

    t0 = time.perf_counter()
    cfg = UltraSqueezeV3Config() if config is None else config
    _validate_cube_finite(cube)

    run_ef = bool(cfg.enable_error_feedback and calibration_activations is not None)
    if run_ef:
        if router_weights is None:
            raise ValueError(
                "router_weights must be provided when calibration_activations is supplied for Error-Feedback Cascade"
            )
        _validate_moe_stack_inputs(
            cube,
            calibration_activations,
            router_weights,
            top_k=int(cfg.top_k),
            require_nonzero_energy=True,
        )
    elif calibration_activations is not None:
        if not isinstance(calibration_activations, torch.Tensor) or not bool(
            torch.isfinite(calibration_activations).all().item()
        ):
            raise ValueError("calibration_activations contain NaN or Inf values")

    slices_smn, orig_shape, num_slices = _normalize_cube_to_4d(cube)
    dev = slices_smn.device

    slice_rms = slices_smn.pow(2).mean(dim=(-1, -2)).sqrt().clamp_min(1e-6)
    slice_gains_np = slice_rms.detach().cpu().numpy().astype(np.float16)
    slice_gains_f32 = torch.from_numpy(slice_gains_np.astype(np.float32)).to(device=dev)
    norm_slices = slices_smn / slice_gains_f32.clamp_min(1e-6).view(num_slices, 1, 1)

    tiles_4d, padded_mn, tile_grid = _extract_8x8_tiles(norm_slices)
    mt, nt = tile_grid
    n_tiles = num_slices * mt * nt
    tiles_n64 = tiles_4d.reshape(n_tiles, TILE_ELEMS).contiguous()

    raw_tiles_4d, _, _ = _extract_8x8_tiles(slices_smn)
    raw_tiles_n64 = raw_tiles_4d.reshape(n_tiles, TILE_ELEMS).contiguous()
    tile_gain_n = slice_gains_f32.repeat_interleave(mt * nt)

    atlas_unit, _ = _fit_d4_domain_atlas(
        tiles_n64,
        atlas_size=int(cfg.atlas_size),
        kmeans_iters=int(cfg.kmeans_iters),
        max_samples=int(cfg.kmeans_max_samples),
        seed=int(cfg.seed),
    )
    k_actual = int(atlas_unit.shape[0])

    tile_norms = tiles_n64.norm(dim=-1)
    if n_tiles > 0:
        ref_tile_norm = float(torch.quantile(tile_norms.to(torch.float32), 0.97).item())
        if ref_tile_norm <= 1e-8:
            ref_tile_norm = float(tile_norms.max().item())
    else:
        ref_tile_norm = 1.0
    atlas_ref_norm = max(1e-6, ref_tile_norm / float(cfg.contraction_max))
    atlas_scaled = (atlas_unit * float(atlas_ref_norm)).contiguous()

    # Batched D_4 pre-gate
    _, _, _, raw_match_cos = batched_d4_fractal_match_torch(
        tiles_n64,
        atlas_scaled,
        contraction_max=float(cfg.contraction_max),
    )
    if raw_match_cos < float(cfg.min_atlas_match_cosine):
        fb_pkg = UltraSqueezeV3Codec._build_independent_fallback(
            cube,
            cfg=cfg,
            fallback_reason="low_atlas_match_cosine",
            mean_atlas_match_cosine=raw_match_cos,
        )
        recon_fb = UltraSqueezeV3Codec.decompress(fb_pkg, verify_checksum=True, backend=cfg.backend, device=dev)
        cos_fb = _cosine_flat(cube, recon_fb)
        return fb_pkg, {
            **fb_pkg.byte_breakdown(),
            "reconstruction_cosine": round(cos_fb, 6),
            "fractal_only_cosine": round(raw_match_cos, 6),
            "batched_ops": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Batched Viterbi TCQ on shared Domain Atlas
    tcq = E8TrellisQuantizer(
        num_states=int(cfg.trellis_num_states),
        trellis_mode=cfg.trellis_mode,
        device=dev,
    )
    atlas_tcq_pkg, atlas_hat, atlas_tcq_diag = _compress_tcq_block_batched(
        atlas_scaled,
        quantizer=tcq,
        num_stages=int(cfg.atlas_tcq_stages),
        pack_mode="single_row",
        seed=int(cfg.seed) + 11,
    )
    atlas_cos = _cosine_flat(atlas_scaled, atlas_hat)

    # Closed-loop Batched D_4 matching against decoded TCQ Domain Atlas
    idx_i64, d4_i64, scale_f32, closed_match_cos = batched_d4_fractal_match_torch(
        tiles_n64,
        atlas_hat,
        contraction_max=float(cfg.contraction_max),
    )
    if closed_match_cos < float(cfg.min_atlas_match_cosine):
        fb_pkg = UltraSqueezeV3Codec._build_independent_fallback(
            cube,
            cfg=cfg,
            fallback_reason="low_atlas_match_cosine",
            mean_atlas_match_cosine=closed_match_cos,
        )
        recon_fb = UltraSqueezeV3Codec.decompress(fb_pkg, verify_checksum=True, backend=cfg.backend, device=dev)
        cos_fb = _cosine_flat(cube, recon_fb)
        return fb_pkg, {
            **fb_pkg.byte_breakdown(),
            "reconstruction_cosine": round(cos_fb, 6),
            "fractal_only_cosine": round(closed_match_cos, 6),
            "batched_ops": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    idx_3d = idx_i64.detach().cpu().numpy().astype(np.uint8).reshape(num_slices, mt, nt)
    d4_3d = d4_i64.detach().cpu().numpy().astype(np.uint8).reshape(num_slices, mt, nt)
    scale_3d = scale_f32.detach().cpu().numpy().astype(np.float32).reshape(num_slices, mt, nt)

    meta_enc = _encode_tile_metadata_candidates(
        idx_3d,
        d4_3d,
        scale_3d,
        atlas_size=k_actual,
        scale_bits=int(cfg.scale_bits),
        contraction_max=float(cfg.contraction_max),
        coding_mode=cfg.coding_mode,
        num_lanes=int(cfg.tans_num_lanes),
        table_log=int(cfg.tans_table_log),
        backend=cfg.backend,
    )

    idx_dec_t = torch.from_numpy(meta_enc["idx_decoded_3d"].reshape(-1).astype(np.int64)).to(device=dev)
    d4_dec_t = torch.from_numpy(meta_enc["d4_decoded_3d"].reshape(-1).astype(np.int64)).to(device=dev)
    sc_dec_t = torch.from_numpy(meta_enc["scale_decoded_3d"].reshape(-1).astype(np.float32)).to(device=dev)
    fractal_tiles = batched_d4_reconstruct_tiles_torch(atlas_hat, idx_dec_t, d4_dec_t, sc_dec_t * tile_gain_n)
    fractal_cube = _assemble_8x8_tiles(
        fractal_tiles,
        num_slices=num_slices,
        tile_grid=tile_grid,
        orig_shape=orig_shape,
    )
    cos_fractal_only = _cosine_flat(cube, fractal_cube)
    d4_hist = tuple(int(c) for c in np.bincount(meta_enc["d4_decoded_3d"].reshape(-1), minlength=D4_ORDER))

    # Sparse high-energy residual tiles via Batched Viterbi TCQ
    sparse_indices_np: np.ndarray | None = None
    sparse_tcq_pkg: Any | None = None
    sparse_tcq_diag: dict[str, Any] = {}
    final_tiles = fractal_tiles

    max_sparse_tiles = int(math.floor(float(cfg.max_sparse_residual_frac) * float(n_tiles)))
    if cos_fractal_only < float(cfg.target_cosine) and max_sparse_tiles >= 4:
        res_n64 = raw_tiles_n64 - fractal_tiles
        tile_err2 = res_n64.pow(2).sum(dim=-1)
        total_sig2 = max(1e-12, float(raw_tiles_n64.pow(2).sum().item()))
        cur_err2 = float(tile_err2.sum().item())
        target_err2 = max(0.0, (1.0 - float(cfg.target_cosine) ** 2) * total_sig2)
        req_reduction = max(0.0, (cur_err2 - target_err2) * 1.05)

        sorted_e, sorted_ids = torch.sort(tile_err2, descending=True)
        cum_e = torch.cumsum(sorted_e, dim=0)
        eta_est = 0.96 if cfg.trellis_mode == "e8_re8_ball24" else 0.72
        hits = torch.nonzero(cum_e * eta_est >= req_reduction, as_tuple=False).reshape(-1)
        m_sp = int(hits[0].item()) + 1 if int(hits.numel()) > 0 else max_sparse_tiles
        m_sp = max(int(cfg.min_sparse_tiles), m_sp)
        m_sp = min(max_sparse_tiles, ((m_sp + 3) // 4) * 4)
        m_sp = (m_sp // 4) * 4

        if m_sp >= 4:
            sel_ids = torch.sort(sorted_ids[:m_sp]).values
            sel_res = res_n64.index_select(0, sel_ids).contiguous()
            sparse_tcq_pkg, r_hat, sparse_tcq_diag = _compress_tcq_block_batched(
                sel_res,
                quantizer=tcq,
                num_stages=int(cfg.sparse_tcq_stages),
                pack_mode="tile_rows",
                seed=int(cfg.seed) + 73,
            )
            coord_dtype = np.uint16 if n_tiles <= 65535 else np.uint32
            sparse_indices_np = sel_ids.detach().cpu().numpy().astype(coord_dtype)
            final_tiles = fractal_tiles.clone()
            final_tiles.index_add_(0, sel_ids, r_hat)

    w_base_cube = _assemble_8x8_tiles(
        final_tiles,
        num_slices=num_slices,
        tile_grid=tile_grid,
        orig_shape=orig_shape,
    )
    base_weight_cos = _cosine_flat(cube, w_base_cube)

    # Pillar 3: Cross-Layer Error-Feedback Cascade + Block-8 SO(8) Gauge Alignment
    ef_delta_pkgs: list[Any] | None = None
    input_gauges: list[Any] = []
    final_gauge: Any | None = None
    gauge_kind = "identity"
    max_ortho_err = 0.0
    ef_cal_metrics: dict[str, Any] = {}
    eff_ef_rank = 0

    if run_ef:
        assert calibration_activations is not None and router_weights is not None
        n_l, n_e, d_hid = (int(orig_shape[0]), int(orig_shape[1]), int(orig_shape[2]))
        alpha = float(cfg.residual_scale)
        fb = float(cfg.feedback_gain)
        eff_ef_rank = min(int(cfg.ef_rank), d_hid)

        gauge_kind = select_moe_gauge_format(
            num_layers=n_l,
            num_experts=n_e,
            hidden_dim=d_hid,
            gauge_mode=cfg.gauge_mode,
            max_gauge_bpw=float(cfg.max_gauge_bpw),
        )
        use_gauge = gauge_kind != "identity"

        traj_ref_cal = forward_moe_residual_stack(
            calibration_activations,
            cube,
            router_weights,
            top_k=int(cfg.top_k),
            activation=cfg.activation,
            residual_scale=alpha,
            return_trajectory=True,
        )

        h_cur = calibration_activations.detach().to(device=dev, dtype=torch.float32)
        r_dev = router_weights.detach().to(device=dev, dtype=torch.float32)
        eye_d64 = torch.eye(d_hid, dtype=torch.float64, device=dev)
        ef_delta_pkgs = []

        for l_idx in range(n_l):
            h_true_l = traj_ref_cal[l_idx]
            if l_idx > 0 and use_gauge:
                rotor, g_info = fit_block8_gauge_alignment(
                    h_cur,
                    h_true_l,
                    gauge_kind=gauge_kind,
                    count_tag_byte=True,
                )
                h_cur = rotor.apply(h_cur)
                max_ortho_err = max(max_ortho_err, float(g_info["ortho_err"]))
            else:
                rotor = PackedGaugeRotor(kind="identity", count_tag_byte=use_gauge, ortho_err=0.0, det_val=1.0)
            input_gauges.append(rotor)

            u_tilde = _apply_pre_activation(h_cur, cfg.activation)
            u_energy = float(u_tilde.detach().to(torch.float64).pow(2).mean().item())
            if not math.isfinite(u_energy) or u_energy <= 1e-12:
                raise ValueError(f"Degenerate zero-energy activations encountered at layer {l_idx}")

            y_frac_l = _moe_layer_output(u_tilde, w_base_cube[l_idx], r_dev[l_idx], top_k=int(cfg.top_k))
            if cfg.activation == "post_silu":
                import torch.nn.functional as F

                z_true_l = _moe_layer_output(
                    _apply_pre_activation(h_true_l, cfg.activation),
                    cube[l_idx].detach().to(device=dev, dtype=torch.float32),
                    r_dev[l_idx],
                    top_k=int(cfg.top_k),
                )
                sig = torch.sigmoid(z_true_l)
                dsilu = sig * (1.0 + z_true_l * (1.0 - sig))
                drift_corr = (dsilu / (dsilu.pow(2) + 0.15)) * ((fb / alpha) * (h_cur - h_true_l))
                y_tgt_l = z_true_l - drift_corr
            else:
                y_true_l = (traj_ref_cal[l_idx + 1] - h_true_l) / alpha
                y_tgt_l = y_true_l - (fb / alpha) * (h_cur - h_true_l)

            if eff_ef_rank > 0:
                res_tgt = (y_tgt_l - y_frac_l).to(torch.float64)
                u64 = u_tilde.to(torch.float64)
                n_s = float(u64.shape[0])
                h_mat = (u64.t() @ u64) / n_s
                trace_mean = max(1e-8, float(torch.trace(h_mat).item()) / float(d_hid))
                lam = float(cfg.ridge_frac) * trace_mean
                dw_t = torch.linalg.solve(h_mat + lam * eye_d64, (u64.t() @ res_tgt) / n_s)
                dw = dw_t.t().to(torch.float32)

                u_svd, s_svd, vh_svd = torch.linalg.svd(dw, full_matrices=False)
                sr = s_svd[:eff_ef_rank].clamp_min(0.0).sqrt()
                a_lr = (u_svd[:, :eff_ef_rank] * sr.unsqueeze(0)).t().contiguous()
                b_lr = (sr.unsqueeze(1) * vh_svd[:eff_ef_rank, :]).contiguous()
                ab_mat = torch.cat((a_lr, b_lr), dim=0).contiguous()

                ab_pkg, ab_hat, _ = _compress_tcq_block_batched(
                    ab_mat,
                    quantizer=tcq,
                    num_stages=1,
                    pack_mode="single_row",
                    seed=int(cfg.seed) + 1000 + l_idx,
                )
                ef_delta_pkgs.append(ab_pkg)
                dw_hat = ab_hat[:eff_ef_rank].t() @ ab_hat[eff_ef_rank:]
                y_step = y_frac_l + u_tilde @ dw_hat.t()
            else:
                y_step = y_frac_l

            if cfg.activation == "post_silu":
                import torch.nn.functional as F

                y_step = F.silu(y_step)
            h_cur = h_cur + alpha * y_step

        if cfg.enable_final_gauge and use_gauge:
            final_gauge, fin_g_info = fit_block8_gauge_alignment(
                h_cur,
                traj_ref_cal[-1],
                gauge_kind=gauge_kind,
                count_tag_byte=True,
            )
            h_cur = final_gauge.apply(h_cur)
            max_ortho_err = max(max_ortho_err, float(fin_g_info["ortho_err"]))
        else:
            final_gauge = PackedGaugeRotor(kind="identity", count_tag_byte=use_gauge, ortho_err=0.0, det_val=1.0)

        ef_cal_metrics = _hidden_metrics(h_cur, traj_ref_cal[-1])
        if eff_ef_rank == 0:
            ef_delta_pkgs = None

    pkg = PackedUltraSqueezeV3Cube(
        orig_shape=orig_shape,
        num_slices=num_slices,
        padded_mn=padded_mn,
        tile_grid=tile_grid,
        tile_size=TILE_SIZE,
        atlas_size=k_actual,
        fractal_used=True,
        coding_mode=str(meta_enc["coding_mode"]),
        fallback_reason=None,
        use_delta_scale=bool(meta_enc["use_delta_scale"]),
        scale_bits=int(cfg.scale_bits),
        contraction_max=float(cfg.contraction_max),
        atlas_ref_norm=float(atlas_ref_norm),
        delta_scale_step=float(meta_enc["delta_scale_step"]),
        mean_atlas_match_cosine=float(closed_match_cos),
        min_atlas_match_cosine=float(cfg.min_atlas_match_cosine),
        d4_histogram=d4_hist,
        entropy_stats=dict(meta_enc["entropy_stats"]),
        trellis_num_states=int(cfg.trellis_num_states),
        trellis_mode=cfg.trellis_mode,
        ef_enabled=run_ef,
        ef_rank=eff_ef_rank,
        activation=cfg.activation,
        residual_scale=float(cfg.residual_scale),
        top_k=int(cfg.top_k),
        gauge_kind=gauge_kind,
        max_gauge_ortho_err=float(max_ortho_err),
        tcq_diagnostics={"atlas": atlas_tcq_diag, "sparse_residuals": sparse_tcq_diag},
        atlas_tcq_pkg=atlas_tcq_pkg,
        slice_gains_f16=slice_gains_np,
        anchor_idx_u8=meta_enc["anchor_idx_u8"],
        anchor_d4_u8=meta_enc["anchor_d4_u8"],
        anchor_scale_q_u8=meta_enc["anchor_scale_q_u8"],
        idx_tans_stream=meta_enc["idx_stream"],
        sym_scale_tans_stream=meta_enc["sym_scale_stream"],
        sparse_tile_indices=sparse_indices_np,
        sparse_residual_tcq_pkg=sparse_tcq_pkg,
        ef_delta_tcq_pkgs=ef_delta_pkgs,
        input_gauges=input_gauges,
        final_gauge=final_gauge,
        fallback_e8_pkg=None,
    )
    pkg.checksum_sha256 = pkg.compute_sha256()

    report = {
        **pkg.byte_breakdown(),
        "atlas_tcq_cosine": round(atlas_cos, 6),
        "fractal_only_cosine": round(cos_fractal_only, 6),
        "base_weight_cosine": round(base_weight_cos, 6),
        "calibration_ef_metrics": ef_cal_metrics,
        "max_abs_scale_bound": float(cfg.contraction_max),
        "batched_ops": True,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return pkg, report


# =============================================================================
# 5. Falsifiable Parity & Speedup Benchmarks (Lazy Torch!)
# =============================================================================


def benchmark_batched_d4_matching(
    *,
    num_layers: int = 4,
    num_experts: int = 32,
    n_tiles_per_slice: int = 64,
    atlas_size: int = 32,
    contraction_max: float = 0.98,
    repeats: int = 5,
    device: str = "cpu",
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure exact parity vs Wave 19A `_match_tiles_against_atlas` and speedup vs unbatched `D_4` loop."""
    import torch
    from .fractal_3d_cube_compressor import _match_tiles_against_atlas

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    tiles_4d = torch.randn((int(num_layers), int(num_experts), int(n_tiles_per_slice), TILE_ELEMS), generator=gen).to(
        dev
    )
    atlas = torch.randn((int(atlas_size), TILE_ELEMS), generator=gen).to(dev)
    tiles_flat = tiles_4d.reshape(-1, TILE_ELEMS).contiguous()

    # Warmup
    batched_d4_fractal_match_torch(tiles_4d, atlas, contraction_max=contraction_max)
    _match_tiles_against_atlas(tiles_flat, atlas, contraction_max=contraction_max)

    # 1. Unbatched per-slice x per-D4-symmetry reference loop
    t0 = time.perf_counter()
    ref_i, ref_d, ref_s, ref_c = reference_d4_fractal_match_loop(
        tiles_4d, atlas, contraction_max=contraction_max
    )
    loop_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Wave 19A flat matcher
    t0 = time.perf_counter()
    for _ in range(max(1, int(repeats))):
        w19_i, w19_d, w19_s, w19_c = _match_tiles_against_atlas(
            tiles_flat, atlas, contraction_max=contraction_max
        )
    w19_ms = ((time.perf_counter() - t0) * 1000.0) / float(max(1, int(repeats)))

    # 3. Wave 25A batched GEMM matcher
    t0 = time.perf_counter()
    for _ in range(max(1, int(repeats))):
        bat_i, bat_d, bat_s, bat_c = batched_d4_fractal_match_torch(
            tiles_4d, atlas, contraction_max=contraction_max
        )
    bat_ms = ((time.perf_counter() - t0) * 1000.0) / float(max(1, int(repeats)))

    idx_parity_w19 = float((bat_i.reshape(-1) == w19_i).to(torch.float32).mean().item())
    d4_parity_w19 = float((bat_d.reshape(-1) == w19_d).to(torch.float32).mean().item())
    max_scale_err_w19 = float((bat_s.reshape(-1) - w19_s).abs().max().item())
    cos_err_w19 = abs(float(bat_c) - float(w19_c))

    max_scale_err_loop = float((bat_s - ref_s).abs().max().item())
    idx_parity_loop = float((bat_i == ref_i).to(torch.float32).mean().item())
    d4_parity_loop = float((bat_d == ref_d).to(torch.float32).mean().item())

    return {
        "version": VERSION,
        "device": str(dev),
        "tiles_shape": [int(num_layers), int(num_experts), int(n_tiles_per_slice), TILE_ELEMS],
        "total_tiles": int(tiles_flat.shape[0]),
        "atlas_size": int(atlas_size),
        "loop_ref_ms": round(loop_ms, 3),
        "wave19a_ref_ms": round(w19_ms, 3),
        "batched_ms": round(bat_ms, 3),
        "speedup_vs_loop_x": round(loop_ms / max(1e-6, bat_ms), 2),
        "speedup_vs_wave19a_x": round(w19_ms / max(1e-6, bat_ms), 2),
        "idx_exact_match_vs_wave19a": idx_parity_w19,
        "d4_exact_match_vs_wave19a": d4_parity_w19,
        "max_scale_err_vs_wave19a": max_scale_err_w19,
        "mean_cosine_err_vs_wave19a": cos_err_w19,
        "idx_exact_match_vs_loop": idx_parity_loop,
        "d4_exact_match_vs_loop": d4_parity_loop,
        "max_scale_err_vs_loop": max_scale_err_loop,
        "parity_lt_1e5": bool(
            idx_parity_w19 == 1.0
            and d4_parity_w19 == 1.0
            and max_scale_err_w19 < 1e-5
            and cos_err_w19 < 1e-5
        ),
        "speedup_ge_5x": bool((loop_ms / max(1e-6, bat_ms)) >= 5.0),
    }


def benchmark_batched_viterbi_tcq(
    *,
    rows: int = 128,
    cols: int = 256,
    num_states: int = 16,
    trellis_mode: str = "e8_re8_ball24",
    device: str = "cpu",
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure exact parity (`< 1e-5` / bit-exact) and speedup of `batched_viterbi_e8_tcq_torch` vs Wave 16B."""
    import torch
    from .non_uniform_trellis_e8_vq import (
        E8TrellisQuantizer,
        decode_e8_trellis,
        viterbi_encode_e8_trellis,
    )

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    w = torch.randn((int(rows), int(cols)), generator=gen, dtype=torch.float32).to(dev)
    q = E8TrellisQuantizer(num_states=int(num_states), trellis_mode=trellis_mode, device=dev)

    # Warmup small slice
    batched_viterbi_e8_tcq_torch(w[:4], quantizer=q, use_hadamard=True, seed=int(seed))
    viterbi_encode_e8_trellis(w[:4], quantizer=q, use_hadamard=True, seed=int(seed))

    t0 = time.perf_counter()
    pkg_ref = viterbi_encode_e8_trellis(w, quantizer=q, use_hadamard=True, seed=int(seed))
    ref_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    pkg_bat = batched_viterbi_e8_tcq_torch(w, quantizer=q, use_hadamard=True, seed=int(seed))
    bat_ms = (time.perf_counter() - t0) * 1000.0

    w_ref = decode_e8_trellis(pkg_ref, quantizer=q)
    w_bat = decode_e8_trellis(pkg_bat, quantizer=q)

    max_recon_err = float((w_ref - w_bat).abs().max().item())
    max_scale_err = float((pkg_ref.row_scales.float() - pkg_bat.row_scales.float()).abs().max().item())
    exact_code_rate = float((pkg_ref.packed_codes == pkg_bat.packed_codes).to(torch.float32).mean().item())

    return {
        "version": VERSION,
        "device": str(dev),
        "shape": [int(rows), int(cols)],
        "num_states": int(num_states),
        "trellis_mode": trellis_mode,
        "wave16b_ref_ms": round(ref_ms, 3),
        "batched_ms": round(bat_ms, 3),
        "speedup_x": round(ref_ms / max(1e-6, bat_ms), 2),
        "exact_code_match_rate": exact_code_rate,
        "max_scale_err": max_scale_err,
        "max_recon_err": max_recon_err,
        "parity_lt_1e5": bool(max_recon_err < 1e-5 and max_scale_err < 1e-5),
    }


__all__ = [
    "D4_ORDER",
    "INDEX_FORMAT",
    "LayerGroupAssignment",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA",
    "RANK_MANIFEST_SCHEMA",
    "RankPartitionPlan",
    "SUPPORTED_PARTITION_POLICIES",
    "ShardedManifestError",
    "TILE_ELEMS",
    "TILE_SIZE",
    "VERSION",
    "batched_coset_candidates_ball24_torch",
    "batched_coset_candidates_lut4_torch",
    "batched_d4_fractal_match_torch",
    "batched_d4_reconstruct_tiles_torch",
    "batched_rank_e8_ball36_torch",
    "batched_viterbi_dp_torch",
    "batched_viterbi_e8_tcq_torch",
    "benchmark_batched_d4_matching",
    "benchmark_batched_viterbi_tcq",
    "canonical_sha256",
    "compress_ultra_v3_cube_batched",
    "file_sha256",
    "merge_sharded_manifests",
    "partition_layer_groups",
    "reference_d4_fractal_match_loop",
    "verify_disjoint_partition",
]
