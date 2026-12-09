"""Wave 5 Sprint 5D — Native 6th Modality: `Omni3DCortex` (3D Intake + Native 3D Mesh / Gaussian Splat Generation).

Designed as a native lobe inside ONE unified HELIX Omni Brain (`enable_3d_cortex=True`,
`< 20 MB` even in BF16 and `< 1 MB` in E8!) while keeping the light browser chat hot path
100% **zero-`torch`** (top-level imports are strictly Python stdlib + NumPy; PyTorch neural
modules load lazily via PEP 562 `__getattr__` only when instantiated):

1. **Zero-Dependency 3D Intake Engine & Parsers (`parse_3d_bytes` / `parse_3d_file`):**
   - Wavefront `.obj` (vertices, optional RGB vertex colors, vertex normals, negative indices, n-gon fan triangulation)
   - `.stl` (BOTH binary 50-byte-record STL with spatial vertex welding AND ASCII STL)
   - `.ply` (BOTH ASCII AND binary little/big-endian meshes, point clouds, and 3D Gaussian Splat `.ply` with `scale_*`, `rot_*`, `opacity`, `f_dc_*`)
   - glTF 2.0 binary `.glb` (header/chunk validation, `POSITION`/`NORMAL`/`COLOR_0`/`indices`, `byteStride`, node TRS & 4x4 matrix transforms)
   - Exact geometric analytics (`Geometry3DStats`): bounding box, centroid, bounding radius, surface area, divergence-theorem signed volume, half-edge manifold & watertight audit, Euler characteristic, degenerate triangle audit, and deterministic area-weighted surface sampling to unit-normalized `(N, 6)` `[x, y, z, nx, ny, nz]`.

2. **Exact Conformal Geometry Synthesis & Zero-Dependency Exporters:**
   - Exact 6-tetrahedron Kuhn **Marching Tetrahedra** (`marching_tetrahedra`) guaranteeing crack-free, outward-oriented, watertight manifold triangle meshes from any scalar SDF field!
   - Geodesic **Subdivided Icosphere** (`build_icosphere`) for ultra-fast closed manifold neural displacement (`V - E + F == 2`).
   - Spec-compliant zero-dependency exporters:
       * `export_mesh_glb`  -> standard binary glTF 2.0 `.glb` (`glTF` magic, positions, normals, optional `COLOR_0`, indices, PBR `pbrMetallicRoughness` material)
       * `export_mesh_obj`  -> Wavefront `.obj` (positions, optional RGB, normals, faces)
       * `export_mesh_stl`  -> Binary or ASCII `.stl`
       * `export_splat_ply` -> Canonical 3D Gaussian Splatting `.ply` (binary or ASCII)

3. **Compact Neural 3D Cortical Modules (lazy `torch`, `< 20 MB` in E8):**
   - `Omni3DPointMeshEncoder` (`nn.Module`): 3D Fourier positional encoding + Perceiver-style cross-attention pooling projecting `(B, N, 6)` meshes/point clouds -> `(B, T_3d, d_model)` shared cortical tokens.
   - `Omni3DTriplaneGenerator` (`nn.Module`): Driven directly by the ONE Omni Brain's shared hidden state `h`, decoding orthogonal `(XY, XZ, YZ)` neural Triplanes -> continuous neural SDF + RGB field (extractable via Marching Tetrahedra or displaced geodesic icosphere) AND a native 3D Gaussian Splat cloud (`positions, normals, scales, rotations, opacities, colors`), with differentiable Eikonal & SDF supervision losses!
   - `Omni3DCortex` (`nn.Module`): Unified 6th-modality lobe combining encoder, generator, `Omni3DCortexConfig`, and exact parameter/byte budget reporting.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

VERSION = "helix-omni-3d-cortex-v1"

# Strict safety bounds against malformed / zip-bomb 3D uploads
MAX_3D_BYTES = 32 * 1024 * 1024  # 32 MiB upload limit
MAX_3D_VERTICES = 2_000_000
MAX_3D_FACES = 4_000_000
SUPPORTED_3D_FORMATS: tuple[str, ...] = ("obj", "stl", "ply", "glb")

# glTF 2.0 binary container constants
_GLB_MAGIC = b"glTF"
_GLB_VERSION = 2
_GLB_CHUNK_JSON = 0x4E4F534A  # "JSON"
_GLB_CHUNK_BIN = 0x004E4942   # "BIN\0"

_GLTF_COMPONENT_DTYPE: dict[int, tuple[str, int]] = {
    5120: ("<i1", 1),  # BYTE
    5121: ("<u1", 1),  # UNSIGNED_BYTE
    5122: ("<i2", 2),  # SHORT
    5123: ("<u2", 2),  # UNSIGNED_SHORT
    5125: ("<u4", 4),  # UNSIGNED_INT
    5126: ("<f4", 4),  # FLOAT
}
_GLTF_TYPE_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# PLY scalar type mapping -> (struct_fmt_char, byte_size, numpy_base_dtype)
_PLY_TYPE_MAP: dict[str, tuple[str, int, str]] = {
    "char": ("b", 1, "i1"),
    "int8": ("b", 1, "i1"),
    "uchar": ("B", 1, "u1"),
    "uint8": ("B", 1, "u1"),
    "short": ("h", 2, "i2"),
    "int16": ("h", 2, "i2"),
    "ushort": ("H", 2, "u2"),
    "uint16": ("H", 2, "u2"),
    "int": ("i", 4, "i4"),
    "int32": ("i", 4, "i4"),
    "uint": ("I", 4, "u4"),
    "uint32": ("I", 4, "u4"),
    "float": ("f", 4, "f4"),
    "float32": ("f", 4, "f4"),
    "double": ("d", 8, "f8"),
    "float64": ("d", 8, "f8"),
}

# Exact 0th-order spherical harmonics constant for 3D Gaussian Splatting RGB <-> SH DC conversion
_SH_C0 = 0.28209479177387814


# =============================================================================
# 1. Pure-Python / NumPy 3D Data Containers & Config (ZERO torch import!)
# =============================================================================
@dataclass
class Omni3DCortexConfig:
    """Configuration for the 6th Modality (`Omni3DCortex`) inside UnifiedOmniBrainModel."""

    enable_3d_cortex: bool = True
    d_model: int = 256
    encoder_hidden: int = 160
    num_tokens: int = 32
    num_sample_points: int = 1024
    fourier_bands: int = 6
    cond_dim: int = 160
    triplane_res: int = 32
    triplane_channels: int = 24
    sdf_hidden: int = 64
    iso_grid_res: int = 16
    icosphere_subdiv: int = 2
    num_splats: int = 256
    default_surface_mode: str = "triplane_sdf"  # "triplane_sdf" | "displaced_icosphere"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def estimate_budget(self) -> dict[str, Any]:
        """Analytical parameter count & footprint across BF16, E8-2bit, and E8-1bit."""
        d = int(self.d_model)
        eh = int(self.encoder_hidden)
        cd = int(self.cond_dim)
        tc = int(self.triplane_channels)
        sh = int(self.sdf_hidden)
        in_p = 6 + 6 * int(self.fourier_bands)
        enc_params = (
            in_p * eh + eh * eh
            + int(self.num_tokens) * eh
            + 4 * eh * eh
            + 2 * eh * eh
            + eh * d
        )
        # Shared 3-plane seed + 3 ConvTranspose2d upsamplers + SDF/RGB MLP + Splat MLP
        gen_params = (
            d * cd
            + cd * (3 * 32 * 4 * 4)
            + (32 * 24 * 16 + 24 * tc * 16 + tc * tc * 9) * 3
            + (tc * 2 + 3) * sh + sh * sh + sh * 4
            + int(self.num_splats) * 16 + (cd + 16) * sh + sh * 14
        )
        total_params = enc_params + gen_params
        bf16_mb = (total_params * 2.0) / (1024.0 * 1024.0)
        e8_2bit_mb = (total_params * 2.1 / 8.0) / (1024.0 * 1024.0)
        e8_1bit_mb = (total_params * 1.05 / 8.0) / (1024.0 * 1024.0)
        return {
            "total_params": int(total_params),
            "encoder_params": int(enc_params),
            "generator_params": int(gen_params),
            "bf16_mb": round(bf16_mb, 3),
            "e8_2bit_mb": round(e8_2bit_mb, 3),
            "e8_1bit_mb": round(e8_1bit_mb, 3),
            "fits_20mb_e8_budget": bool(e8_2bit_mb < 20.0),
        }


@dataclass
class Mesh3D:
    """Indexed triangle mesh in canonical right-handed float32 coordinates."""

    vertices: np.ndarray                      # (V, 3) float32
    faces: np.ndarray                         # (F, 3) int32
    normals: np.ndarray                       # (V, 3) float32 unit normals
    colors: np.ndarray | None = None          # optional (V, 3) float32 RGB in [0, 1]
    format_hint: str = "mesh"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GaussianSplatCloud:
    """Canonical 3D Gaussian Splatting cloud (`K` anisotropic 3D Gaussians)."""

    positions: np.ndarray                     # (K, 3) float32
    normals: np.ndarray                       # (K, 3) float32 unit normals
    scales: np.ndarray                        # (K, 3) float32 strictly > 0
    rotations: np.ndarray                     # (K, 4) float32 unit quaternions [w, x, y, z]
    opacities: np.ndarray                     # (K,) float32 in (0, 1)
    colors: np.ndarray                        # (K, 3) float32 RGB in [0, 1]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Geometry3DStats:
    """Exact geometric & topological audit of a 3D mesh or point/splat cloud."""

    source_format: str
    vertex_count: int
    face_count: int
    point_count: int
    bbox_min: list[float]
    bbox_max: list[float]
    extents: list[float]
    centroid: list[float]
    bounding_radius: float
    surface_area: float
    signed_volume: float
    abs_volume: float
    is_manifold_edges: bool
    is_watertight: bool
    boundary_edge_count: int
    non_manifold_edge_count: int
    degenerate_face_count: int
    euler_characteristic: int | None
    has_normals: bool
    has_colors: bool
    has_gaussian_splats: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Parsed3DAsset:
    """Unified normalized 3D intake representation feeding `Omni3DPointMeshEncoder`."""

    points_normals: np.ndarray                # (N, 6) float32 normalized [x, y, z, nx, ny, nz]
    stats: Geometry3DStats
    mesh: Mesh3D | None = None
    splats: GaussianSplatCloud | None = None
    normalization: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# 2. Core Pure-NumPy Geometry Utilities (Normals, Stats, Sampling, Primitives)
# =============================================================================
def _check_finite_array(arr: np.ndarray, label: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if not bool(np.isfinite(out).all()):
        raise ValueError(f"{label} contains NaN or Inf values")
    return out


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals for an indexed triangle mesh."""
    verts = np.asarray(vertices, dtype=np.float64)
    n_v = int(verts.shape[0])
    if n_v == 0:
        return np.zeros((0, 3), dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    if f.size == 0:
        # Radial fallback for pure point clouds
        c = verts.mean(axis=0, keepdims=True)
        d = verts - c
        nrm = np.linalg.norm(d, axis=-1, keepdims=True)
        safe = np.where(nrm > 1e-12, d / np.maximum(nrm, 1e-12), np.array([[0.0, 1.0, 0.0]], dtype=np.float64))
        return safe.astype(np.float32)

    v0 = verts[f[:, 0]]
    v1 = verts[f[:, 1]]
    v2 = verts[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # magnitude = 2 * triangle area (natural area weighting!)
    acc = np.zeros((n_v, 3), dtype=np.float64)
    np.add.at(acc, f[:, 0], fn)
    np.add.at(acc, f[:, 1], fn)
    np.add.at(acc, f[:, 2], fn)
    lengths = np.linalg.norm(acc, axis=-1, keepdims=True)
    # Fallback to radial direction for any isolated vertex
    fallback = verts - verts.mean(axis=0, keepdims=True)
    fb_len = np.linalg.norm(fallback, axis=-1, keepdims=True)
    fb_unit = np.where(fb_len > 1e-12, fallback / np.maximum(fb_len, 1e-12), np.array([[0.0, 1.0, 0.0]], dtype=np.float64))
    unit = np.where(lengths > 1e-12, acc / np.maximum(lengths, 1e-12), fb_unit)
    return unit.astype(np.float32)


def compute_geometry_stats(
    *,
    vertices: np.ndarray,
    faces: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    splats: GaussianSplatCloud | None = None,
    source_format: str = "mesh",
) -> Geometry3DStats:
    """Compute exact bounding box, surface area, signed volume, manifold & watertight checks."""
    verts = _check_finite_array(vertices, "vertices").reshape(-1, 3)
    n_v = int(verts.shape[0])
    if n_v == 0:
        raise ValueError("3D asset has zero vertices/points")

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    centroid = verts.mean(axis=0)
    radius = float(np.linalg.norm(verts - centroid[None, :], axis=-1).max())

    f_arr = np.zeros((0, 3), dtype=np.int64) if (faces is None or np.asarray(faces).size == 0) else np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    n_f = int(f_arr.shape[0])
    surface_area = 0.0
    signed_vol = 0.0
    degenerate_count = 0
    boundary_edges = 0
    non_manifold_edges = 0
    is_manifold = False
    is_watertight = False
    euler_chi: int | None = None

    if n_f > 0:
        if int(f_arr.min()) < 0 or int(f_arr.max()) >= n_v:
            raise ValueError(f"Face indices out of bounds for {n_v} vertices")
        v0 = verts[f_arr[:, 0]].astype(np.float64)
        v1 = verts[f_arr[:, 1]].astype(np.float64)
        v2 = verts[f_arr[:, 2]].astype(np.float64)
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=-1)
        surface_area = float(areas.sum())
        # Divergence theorem: V = (1/6) sum v0 . (v1 x v2)
        signed_vol = float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)

        same_idx = (f_arr[:, 0] == f_arr[:, 1]) | (f_arr[:, 1] == f_arr[:, 2]) | (f_arr[:, 2] == f_arr[:, 0])
        degenerate_count = int(np.logical_or(same_idx, areas <= 1e-12).sum())

        # Exact edge-manifold and watertightness audit over all 3F half-edges
        e0 = f_arr[:, [0, 1]]
        e1 = f_arr[:, [1, 2]]
        e2 = f_arr[:, [2, 0]]
        dir_edges = np.concatenate([e0, e1, e2], axis=0)  # (3F, 2)
        undir = np.sort(dir_edges, axis=1)
        # Pack (u, v) into int64 keys for O(F log F) vectorized counting
        stride = np.int64(max(1, n_v))
        undir_keys = undir[:, 0].astype(np.int64) * stride + undir[:, 1].astype(np.int64)
        _, u_counts = np.unique(undir_keys, return_counts=True)
        n_unique_edges = int(u_counts.size)
        boundary_edges = int((u_counts == 1).sum())
        gt2_edges = int((u_counts > 2).sum())

        # Also check consistent winding: a directed edge appearing > 1 time indicates flipped orientation or non-manifold pinch
        dir_keys = dir_edges[:, 0].astype(np.int64) * stride + dir_edges[:, 1].astype(np.int64)
        _, d_counts = np.unique(dir_keys, return_counts=True)
        dup_dir_edges = int((d_counts > 1).sum())

        non_manifold_edges = gt2_edges + dup_dir_edges
        is_manifold = bool(non_manifold_edges == 0 and n_f > 0)
        is_watertight = bool(is_manifold and boundary_edges == 0 and degenerate_count == 0)
        used_verts = int(np.unique(f_arr).size)
        euler_chi = used_verts - n_unique_edges + n_f

    return Geometry3DStats(
        source_format=str(source_format),
        vertex_count=n_v,
        face_count=n_f,
        point_count=int(splats.positions.shape[0]) if splats is not None else n_v,
        bbox_min=[round(float(x), 6) for x in bmin],
        bbox_max=[round(float(x), 6) for x in bmax],
        extents=[round(float(x), 6) for x in ext],
        centroid=[round(float(x), 6) for x in centroid],
        bounding_radius=round(radius, 6),
        surface_area=round(surface_area, 6),
        signed_volume=round(signed_vol, 6),
        abs_volume=round(abs(signed_vol), 6),
        is_manifold_edges=is_manifold,
        is_watertight=is_watertight,
        boundary_edge_count=boundary_edges,
        non_manifold_edge_count=non_manifold_edges,
        degenerate_face_count=degenerate_count,
        euler_characteristic=euler_chi,
        has_normals=normals is not None and np.asarray(normals).shape == (n_v, 3),
        has_colors=colors is not None and np.asarray(colors).shape == (n_v, 3),
        has_gaussian_splats=splats is not None,
    )


def normalize_and_sample_points(
    *,
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray | None = None,
    num_points: int = 1024,
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample & normalize a 3D mesh or point cloud into `(N, 6)` `[x, y, z, nx, ny, nz]` in unit sphere."""
    verts = _check_finite_array(vertices, "vertices").reshape(-1, 3)
    nrms = _check_finite_array(normals, "normals").reshape(-1, 3)
    if verts.shape != nrms.shape:
        raise ValueError(f"vertices shape {verts.shape} != normals shape {nrms.shape}")
    n_out = max(1, int(num_points))
    rng = np.random.default_rng(int(seed))

    centroid = verts.mean(axis=0, dtype=np.float64)
    centered = verts.astype(np.float64) - centroid[None, :]
    scale = float(np.linalg.norm(centered, axis=-1).max())
    if not math.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    v_norm = (centered / scale).astype(np.float32)

    f_arr = None if (faces is None or np.asarray(faces).size == 0) else np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if f_arr is not None and f_arr.shape[0] > 0:
        v0 = v_norm[f_arr[:, 0]]
        v1 = v_norm[f_arr[:, 1]]
        v2 = v_norm[f_arr[:, 2]]
        tri_cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(tri_cross, axis=-1).astype(np.float64)
        total_area = float(areas.sum())
        if total_area > 1e-12:
            probs = areas / total_area
            chosen_f = rng.choice(f_arr.shape[0], size=n_out, replace=True, p=probs)
            # Uniform barycentric sampling over each triangle (Osada et al.)
            r1 = np.sqrt(rng.random(n_out, dtype=np.float32))[:, None]
            r2 = rng.random(n_out, dtype=np.float32)[:, None]
            w0 = 1.0 - r1
            w1 = r1 * (1.0 - r2)
            w2 = r1 * r2
            tri = f_arr[chosen_f]
            pts = w0 * v_norm[tri[:, 0]] + w1 * v_norm[tri[:, 1]] + w2 * v_norm[tri[:, 2]]
            pn = w0 * nrms[tri[:, 0]] + w1 * nrms[tri[:, 1]] + w2 * nrms[tri[:, 2]]
        else:
            idx = rng.choice(v_norm.shape[0], size=n_out, replace=(v_norm.shape[0] < n_out))
            pts = v_norm[idx]
            pn = nrms[idx]
    else:
        idx = rng.choice(v_norm.shape[0], size=n_out, replace=(v_norm.shape[0] < n_out))
        pts = v_norm[idx]
        pn = nrms[idx]

    pn_len = np.linalg.norm(pn, axis=-1, keepdims=True)
    pn_unit = np.where(pn_len > 1e-8, pn / np.maximum(pn_len, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    out6 = np.concatenate([pts.astype(np.float32), pn_unit.astype(np.float32)], axis=-1)
    norm_meta = {
        "centroid": [round(float(x), 6) for x in centroid],
        "scale": round(float(scale), 6),
        "num_points": n_out,
    }
    return out6, norm_meta


def weld_vertices(vertices: np.ndarray, faces: np.ndarray, *, tol: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Spatially weld coincident triangle vertices (critical for STL watertightness!)."""
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if verts.shape[0] == 0:
        return verts, f
    quant = np.round(verts.astype(np.float64) / float(tol)).astype(np.int64)
    # Lexicographic unique over rows using structured void view
    q_c = np.ascontiguousarray(quant)
    view = q_c.view(np.dtype((np.void, q_c.dtype.itemsize * 3))).ravel()
    _, first_idx, inv = np.unique(view, return_index=True, return_inverse=True)
    # Preserve deterministic order by sorting first_idx
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(order.size, dtype=order.dtype)
    new_verts = verts[first_idx[order]].copy()
    new_faces = remap[inv[f]].astype(np.int32)
    return new_verts, new_faces


# =============================================================================
# 3. Zero-Dependency 3D Parsers (.obj, .stl ASCII/Binary, .ply, .glb)
# =============================================================================
def parse_obj_bytes(raw: bytes) -> Mesh3D:
    """Parse Wavefront `.obj` bytes (positions, optional RGB, normals, negative indices, n-gon triangulation)."""
    if len(raw) > MAX_3D_BYTES:
        raise ValueError(f"OBJ payload exceeds {MAX_3D_BYTES // (1024 * 1024)} MiB limit")
    text = raw.decode("utf-8", errors="replace")
    verts: list[tuple[float, float, float]] = []
    colors: list[tuple[float, float, float]] = []
    has_colors = True
    vns: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    face_vn_idx: list[tuple[int, int, int]] = []
    all_have_vn = True

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            if len(verts) >= MAX_3D_VERTICES:
                raise ValueError(f"OBJ vertex count exceeds limit {MAX_3D_VERTICES}")
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            verts.append((x, y, z))
            if len(parts) >= 7:
                colors.append((float(parts[4]), float(parts[5]), float(parts[6])))
            else:
                has_colors = False
        elif tag == "vn" and len(parts) >= 4:
            vns.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "f" and len(parts) >= 4:
            n_v = len(verts)
            n_vn = len(vns)
            poly_v: list[int] = []
            poly_vn: list[int] = []
            for tok in parts[1:]:
                segs = tok.split("/")
                vi = int(segs[0])
                vi = (n_v + vi) if vi < 0 else (vi - 1)
                if not (0 <= vi < n_v):
                    raise ValueError(f"OBJ face vertex index out of range: {segs[0]}")
                poly_v.append(vi)
                if len(segs) >= 3 and segs[2]:
                    ni = int(segs[2])
                    ni = (n_vn + ni) if ni < 0 else (ni - 1)
                    if 0 <= ni < n_vn:
                        poly_vn.append(ni)
                    else:
                        all_have_vn = False
                else:
                    all_have_vn = False
            # Fan triangulation for triangles, quads, and convex n-gons
            for k in range(1, len(poly_v) - 1):
                if len(faces) >= MAX_3D_FACES:
                    raise ValueError(f"OBJ face count exceeds limit {MAX_3D_FACES}")
                faces.append((poly_v[0], poly_v[k], poly_v[k + 1]))
                if all_have_vn and len(poly_vn) == len(poly_v):
                    face_vn_idx.append((poly_vn[0], poly_vn[k], poly_vn[k + 1]))

    if not verts:
        raise ValueError("OBJ payload contains zero vertices")
    v_arr = _check_finite_array(np.asarray(verts, dtype=np.float32), "OBJ vertices")
    f_arr = np.asarray(faces, dtype=np.int32).reshape(-1, 3) if faces else np.zeros((0, 3), dtype=np.int32)
    c_arr = (
        np.clip(_check_finite_array(np.asarray(colors, dtype=np.float32), "OBJ colors"), 0.0, 1.0)
        if (has_colors and len(colors) == len(verts))
        else None
    )

    if vns and all_have_vn and len(face_vn_idx) == len(faces) and len(faces) > 0:
        vn_arr = _check_finite_array(np.asarray(vns, dtype=np.float32), "OBJ normals")
        n_acc = np.zeros_like(v_arr, dtype=np.float64)
        f_np = f_arr.reshape(-1)
        fn_np = np.asarray(face_vn_idx, dtype=np.int64).reshape(-1)
        np.add.at(n_acc, f_np, vn_arr[fn_np])
        n_len = np.linalg.norm(n_acc, axis=-1, keepdims=True)
        norms = np.where(n_len > 1e-8, n_acc / np.maximum(n_len, 1e-8), compute_vertex_normals(v_arr, f_arr)).astype(np.float32)
    elif vns and len(vns) == len(verts) and len(faces) == 0:
        vn_arr = _check_finite_array(np.asarray(vns, dtype=np.float32), "OBJ normals")
        n_len = np.linalg.norm(vn_arr, axis=-1, keepdims=True)
        norms = np.where(n_len > 1e-8, vn_arr / np.maximum(n_len, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    else:
        norms = compute_vertex_normals(v_arr, f_arr)

    return Mesh3D(vertices=v_arr, faces=f_arr, normals=norms, colors=c_arr, format_hint="obj")


def parse_stl_bytes(raw: bytes, *, weld_tol: float = 1e-5) -> Mesh3D:
    """Parse BOTH binary STL (50-byte records) AND ASCII STL with automatic vertex welding."""
    if len(raw) > MAX_3D_BYTES:
        raise ValueError(f"STL payload exceeds {MAX_3D_BYTES // (1024 * 1024)} MiB limit")
    if len(raw) < 15:
        raise ValueError("STL payload is too short")

    # Authoritative binary STL length check FIRST (binary STL headers can start with b'solid'!)
    is_binary = False
    if len(raw) >= 84:
        tri_count = struct.unpack_from("<I", raw, 80)[0]
        if tri_count > 0 and (84 + int(tri_count) * 50) == len(raw):
            is_binary = True

    if is_binary:
        tri_count = int(struct.unpack_from("<I", raw, 80)[0])
        if tri_count > MAX_3D_FACES:
            raise ValueError(f"Binary STL triangle count {tri_count} exceeds limit {MAX_3D_FACES}")
        rec_dtype = np.dtype([
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ])
        recs = np.frombuffer(raw, dtype=rec_dtype, count=tri_count, offset=84)
        tris = np.stack([recs["v0"], recs["v1"], recs["v2"]], axis=1)  # (F, 3, 3)
        raw_verts = _check_finite_array(tris.reshape(-1, 3), "Binary STL vertices")
        raw_faces = np.arange(tri_count * 3, dtype=np.int32).reshape(tri_count, 3)
    else:
        text = raw.decode("utf-8", errors="replace")
        v_list: list[tuple[float, float, float]] = []
        for line in text.splitlines():
            s = line.strip()
            if s.lower().startswith("vertex "):
                parts = s.split()
                if len(parts) >= 4:
                    v_list.append((float(parts[1]), float(parts[2]), float(parts[3])))
                    if len(v_list) > MAX_3D_FACES * 3:
                        raise ValueError("ASCII STL vertex count exceeds limit")
        if len(v_list) < 3 or (len(v_list) % 3) != 0:
            raise ValueError(f"Invalid ASCII STL: expected multiple of 3 vertices, got {len(v_list)}")
        tri_count = len(v_list) // 3
        raw_verts = _check_finite_array(np.asarray(v_list, dtype=np.float32), "ASCII STL vertices")
        raw_faces = np.arange(tri_count * 3, dtype=np.int32).reshape(tri_count, 3)

    if weld_tol > 0.0:
        verts, faces = weld_vertices(raw_verts, raw_faces, tol=weld_tol)
    else:
        verts, faces = raw_verts, raw_faces
    norms = compute_vertex_normals(verts, faces)
    return Mesh3D(
        vertices=verts,
        faces=faces,
        normals=norms,
        format_hint="stl",
        metadata={"stl_encoding": "binary" if is_binary else "ascii"},
    )


def parse_ply_bytes(raw: bytes) -> tuple[Mesh3D | None, GaussianSplatCloud | None]:
    """Parse ASCII & binary (LE/BE) `.ply` meshes, point clouds, and 3D Gaussian Splats."""
    if len(raw) > MAX_3D_BYTES:
        raise ValueError(f"PLY payload exceeds {MAX_3D_BYTES // (1024 * 1024)} MiB limit")
    if not raw.startswith(b"ply"):
        raise ValueError("Invalid PLY magic header (must start with 'ply')")

    # Locate end_header cleanly
    marker_lf = b"end_header\n"
    marker_crlf = b"end_header\r\n"
    pos_lf = raw.find(marker_lf)
    pos_crlf = raw.find(marker_crlf)
    if pos_lf >= 0 and (pos_crlf < 0 or pos_lf < pos_crlf):
        hdr_end = pos_lf + len(marker_lf)
    elif pos_crlf >= 0:
        hdr_end = pos_crlf + len(marker_crlf)
    else:
        raise ValueError("Malformed PLY: missing end_header")

    header_lines = raw[:hdr_end].decode("ascii", errors="replace").splitlines()
    fmt = ""
    elements: list[dict[str, Any]] = []
    cur_elem: dict[str, Any] | None = None

    for line in header_lines[1:]:
        s = line.strip()
        if not s or s.startswith("comment") or s.startswith("obj_info"):
            continue
        if s == "end_header":
            break
        parts = s.split()
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1].lower()
        elif parts[0] == "element" and len(parts) >= 3:
            cur_elem = {"name": parts[1], "count": int(parts[2]), "props": []}
            elements.append(cur_elem)
        elif parts[0] == "property" and cur_elem is not None:
            if len(parts) >= 5 and parts[1] == "list":
                cur_elem["props"].append({"kind": "list", "count_type": parts[2], "item_type": parts[3], "name": parts[4]})
            elif len(parts) >= 3:
                cur_elem["props"].append({"kind": "scalar", "type": parts[1], "name": parts[2]})

    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"Unsupported PLY format {fmt!r}")

    vert_props: dict[str, np.ndarray] = {}
    faces_list: list[tuple[int, int, int]] = []
    v_count = 0

    if fmt == "ascii":
        body_lines = [ln.strip() for ln in raw[hdr_end:].decode("utf-8", errors="replace").splitlines() if ln.strip()]
        cursor = 0
        for el in elements:
            cnt = int(el["count"])
            if el["name"] == "vertex":
                if cnt > MAX_3D_VERTICES:
                    raise ValueError(f"PLY vertex count {cnt} exceeds limit {MAX_3D_VERTICES}")
                v_count = cnt
                scalar_props = [p for p in el["props"] if p["kind"] == "scalar"]
                if cursor + cnt > len(body_lines):
                    raise ValueError("Truncated ASCII PLY vertex data")
                rows = np.empty((cnt, len(scalar_props)), dtype=np.float64)
                for i in range(cnt):
                    toks = body_lines[cursor + i].split()
                    if len(toks) < len(scalar_props):
                        raise ValueError(f"Truncated ASCII PLY vertex row {i}")
                    for j in range(len(scalar_props)):
                        rows[i, j] = float(toks[j])
                for j, p in enumerate(scalar_props):
                    vert_props[p["name"]] = rows[:, j]
                cursor += cnt
            elif el["name"] == "face":
                if cnt > MAX_3D_FACES:
                    raise ValueError(f"PLY face count {cnt} exceeds limit {MAX_3D_FACES}")
                if cursor + cnt > len(body_lines):
                    raise ValueError("Truncated ASCII PLY face data")
                for i in range(cnt):
                    toks = body_lines[cursor + i].split()
                    if not toks:
                        continue
                    k = int(toks[0])
                    idxs = [int(toks[1 + j]) for j in range(k)]
                    for t in range(1, k - 1):
                        faces_list.append((idxs[0], idxs[t], idxs[t + 1]))
                cursor += cnt
            else:
                cursor += cnt
    else:
        endian = "<" if fmt == "binary_little_endian" else ">"
        offset = hdr_end
        n_raw = len(raw)
        for el in elements:
            cnt = int(el["count"])
            has_list = any(p["kind"] == "list" for p in el["props"])
            if el["name"] == "vertex" and not has_list:
                if cnt > MAX_3D_VERTICES:
                    raise ValueError(f"PLY vertex count {cnt} exceeds limit {MAX_3D_VERTICES}")
                v_count = cnt
                dt_fields = []
                row_bytes = 0
                for p in el["props"]:
                    if p["type"] not in _PLY_TYPE_MAP:
                        raise ValueError(f"Unsupported PLY property type {p['type']!r}")
                    _, sz, np_t = _PLY_TYPE_MAP[p["type"]]
                    dt_fields.append((p["name"], endian + np_t))
                    row_bytes += sz
                need = cnt * row_bytes
                if offset + need > n_raw:
                    raise ValueError("Truncated binary PLY vertex payload")
                arr = np.frombuffer(raw, dtype=np.dtype(dt_fields), count=cnt, offset=offset)
                for p in el["props"]:
                    vert_props[p["name"]] = arr[p["name"]].astype(np.float64)
                offset += need
            elif el["name"] == "face":
                if cnt > MAX_3D_FACES:
                    raise ValueError(f"PLY face count {cnt} exceeds limit {MAX_3D_FACES}")
                for _ in range(cnt):
                    for p in el["props"]:
                        if p["kind"] == "list":
                            c_ch, c_sz, _ = _PLY_TYPE_MAP[p["count_type"]]
                            i_ch, i_sz, _ = _PLY_TYPE_MAP[p["item_type"]]
                            if offset + c_sz > n_raw:
                                raise ValueError("Truncated binary PLY face count")
                            k = int(struct.unpack_from(endian + c_ch, raw, offset)[0])
                            offset += c_sz
                            if offset + k * i_sz > n_raw:
                                raise ValueError("Truncated binary PLY face indices")
                            idxs = struct.unpack_from(f"{endian}{k}{i_ch}", raw, offset)
                            offset += k * i_sz
                            if p["name"] in ("vertex_indices", "vertex_index"):
                                for t in range(1, k - 1):
                                    faces_list.append((int(idxs[0]), int(idxs[t]), int(idxs[t + 1])))
                        else:
                            _, sz, _ = _PLY_TYPE_MAP[p["type"]]
                            offset += sz
            else:
                # Skip unrecognized elements safely
                if not has_list:
                    row_sz = sum(_PLY_TYPE_MAP[p["type"]][1] for p in el["props"])
                    offset += cnt * row_sz
                else:
                    for _ in range(cnt):
                        for p in el["props"]:
                            if p["kind"] == "list":
                                c_ch, c_sz, _ = _PLY_TYPE_MAP[p["count_type"]]
                                _, i_sz, _ = _PLY_TYPE_MAP[p["item_type"]]
                                k = int(struct.unpack_from(endian + c_ch, raw, offset)[0])
                                offset += c_sz + k * i_sz
                            else:
                                offset += _PLY_TYPE_MAP[p["type"]][1]

    if v_count == 0 or not all(k in vert_props for k in ("x", "y", "z")):
        raise ValueError("PLY missing required x/y/z vertex coordinates")

    verts = _check_finite_array(
        np.stack([vert_props["x"], vert_props["y"], vert_props["z"]], axis=-1),
        "PLY vertices",
    )
    f_arr = np.asarray(faces_list, dtype=np.int32).reshape(-1, 3) if faces_list else np.zeros((0, 3), dtype=np.int32)
    if f_arr.size > 0 and (int(f_arr.min()) < 0 or int(f_arr.max()) >= v_count):
        raise ValueError(f"PLY face indices out of bounds for {v_count} vertices")

    if all(k in vert_props for k in ("nx", "ny", "nz")):
        raw_n = _check_finite_array(
            np.stack([vert_props["nx"], vert_props["ny"], vert_props["nz"]], axis=-1),
            "PLY normals",
        )
        nl = np.linalg.norm(raw_n, axis=-1, keepdims=True)
        norms = np.where(nl > 1e-8, raw_n / np.maximum(nl, 1e-8), compute_vertex_normals(verts, f_arr)).astype(np.float32)
    else:
        norms = compute_vertex_normals(verts, f_arr)

    colors: np.ndarray | None = None
    if all(k in vert_props for k in ("red", "green", "blue")):
        rgb = np.stack([vert_props["red"], vert_props["green"], vert_props["blue"]], axis=-1).astype(np.float32)
        if float(rgb.max()) > 1.0:
            rgb = rgb / 255.0
        colors = np.clip(_check_finite_array(rgb, "PLY colors"), 0.0, 1.0)
    elif all(k in vert_props for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        sh_dc = np.stack([vert_props["f_dc_0"], vert_props["f_dc_1"], vert_props["f_dc_2"]], axis=-1).astype(np.float32)
        colors = np.clip(_check_finite_array(0.5 + _SH_C0 * sh_dc, "PLY SH colors"), 0.0, 1.0)

    # Detect canonical 3D Gaussian Splatting properties
    splats: GaussianSplatCloud | None = None
    has_gs = all(k in vert_props for k in ("scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity"))
    if has_gs:
        log_scales = _check_finite_array(
            np.stack([vert_props["scale_0"], vert_props["scale_1"], vert_props["scale_2"]], axis=-1),
            "PLY splat scales",
        )
        scales = np.exp(np.clip(log_scales, -10.0, 4.0)).astype(np.float32)
        rots = _check_finite_array(
            np.stack([vert_props["rot_0"], vert_props["rot_1"], vert_props["rot_2"], vert_props["rot_3"]], axis=-1),
            "PLY splat rotations",
        )
        r_len = np.linalg.norm(rots, axis=-1, keepdims=True)
        rots = np.where(r_len > 1e-8, rots / np.maximum(r_len, 1e-8), np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
        op_logits = _check_finite_array(vert_props["opacity"], "PLY splat opacities")
        opacities = (1.0 / (1.0 + np.exp(-np.clip(op_logits, -12.0, 12.0)))).astype(np.float32)
        splat_cols = colors if colors is not None else np.full((v_count, 3), 0.7, dtype=np.float32)
        splats = GaussianSplatCloud(
            positions=verts,
            normals=norms,
            scales=scales,
            rotations=rots.astype(np.float32),
            opacities=opacities,
            colors=splat_cols,
            metadata={"ply_format": fmt},
        )

    mesh = Mesh3D(
        vertices=verts,
        faces=f_arr,
        normals=norms,
        colors=colors,
        format_hint="ply",
        metadata={"ply_format": fmt},
    )
    return mesh, splats


def _gltf_read_accessor(gltf: dict[str, Any], bin_data: bytes, acc_idx: int) -> np.ndarray:
    """Safely read & bounds-check a glTF 2.0 binary accessor (supporting byteStride & normalization)."""
    accessors = gltf.get("accessors") or []
    views = gltf.get("bufferViews") or []
    if not (0 <= int(acc_idx) < len(accessors)):
        raise ValueError(f"glTF accessor index {acc_idx} out of bounds")
    acc = accessors[int(acc_idx)]
    bv_idx = acc.get("bufferView")
    if bv_idx is None or not (0 <= int(bv_idx) < len(views)):
        raise ValueError(f"glTF accessor {acc_idx} missing valid bufferView")
    bv = views[int(bv_idx)]

    comp_type = int(acc["componentType"])
    if comp_type not in _GLTF_COMPONENT_DTYPE:
        raise ValueError(f"Unsupported glTF componentType {comp_type}")
    dt_str, comp_sz = _GLTF_COMPONENT_DTYPE[comp_type]
    acc_type = str(acc["type"])
    if acc_type not in _GLTF_TYPE_COMPONENTS:
        raise ValueError(f"Unsupported glTF accessor type {acc_type!r}")
    n_comp = _GLTF_TYPE_COMPONENTS[acc_type]
    count = int(acc["count"])
    if count < 0 or count > MAX_3D_FACES * 3:
        raise ValueError(f"glTF accessor count {count} exceeds bounds")
    if count == 0:
        return np.empty((0, n_comp) if n_comp > 1 else (0,), dtype=np.dtype(dt_str))

    bv_off = int(bv.get("byteOffset", 0))
    bv_len = int(bv.get("byteLength", 0))
    acc_off = int(acc.get("byteOffset", 0))
    elem_sz = comp_sz * n_comp
    stride = int(bv.get("byteStride") or elem_sz)
    if stride < elem_sz:
        raise ValueError(f"Invalid glTF byteStride {stride} < element size {elem_sz}")
    start = bv_off + acc_off
    end = start + (0 if count == 0 else (count - 1) * stride + elem_sz)
    if start < 0 or end > len(bin_data) or (bv_off + bv_len) > len(bin_data):
        raise ValueError("glTF accessor exceeds BIN buffer bounds")

    if stride == elem_sz:
        arr = np.frombuffer(bin_data, dtype=np.dtype(dt_str), count=count * n_comp, offset=start).copy()
        arr = arr.reshape(count, n_comp) if n_comp > 1 else arr
    else:
        raw_slice = np.frombuffer(bin_data, dtype=np.uint8, count=(count - 1) * stride + elem_sz, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw_slice, shape=(count, elem_sz), strides=(stride, 1))
        arr = np.ascontiguousarray(rows).view(np.dtype(dt_str)).reshape(count, n_comp)
        if n_comp == 1:
            arr = arr.reshape(count)

    if acc.get("normalized"):
        if comp_type == 5121:
            arr = arr.astype(np.float32) / 255.0
        elif comp_type == 5123:
            arr = arr.astype(np.float32) / 65535.0
        elif comp_type == 5120:
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif comp_type == 5122:
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)
    return arr


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    """Compute column-major glTF 2.0 4x4 local transform matrix for a scene node."""
    if "matrix" in node and len(node["matrix"]) == 16:
        # glTF matrices are column-major -> transpose to standard row-major M @ v
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    mat = np.eye(4, dtype=np.float64)
    if "scale" in node:
        sx, sy, sz = (float(x) for x in node["scale"][:3])
        mat[0, 0] *= sx
        mat[1, 1] *= sy
        mat[2, 2] *= sz
    if "rotation" in node:
        qx, qy, qz, qw = (float(x) for x in node["rotation"][:4])
        n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if n > 1e-12:
            qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
        rot = np.array([
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ], dtype=np.float64)
        r4 = np.eye(4, dtype=np.float64)
        r4[:3, :3] = rot
        mat = r4 @ mat
    if "translation" in node:
        tx, ty, tz = (float(x) for x in node["translation"][:3])
        mat[0, 3] += tx
        mat[1, 3] += ty
        mat[2, 3] += tz
    return mat


def parse_glb_bytes(raw: bytes) -> Mesh3D:
    """Parse standard glTF 2.0 binary (`.glb`) into a canonical `Mesh3D` (zero external libraries!)."""
    if len(raw) > MAX_3D_BYTES:
        raise ValueError(f"GLB payload exceeds {MAX_3D_BYTES // (1024 * 1024)} MiB limit")
    if len(raw) < 20:
        raise ValueError("GLB payload shorter than 20 bytes")
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != _GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic {magic!r}; expected b'glTF'")
    if version != _GLB_VERSION:
        raise ValueError(f"Unsupported GLB version {version}; expected 2")
    if total_len > len(raw) or total_len < 20:
        raise ValueError(f"GLB header length {total_len} inconsistent with payload {len(raw)}")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_data = b""
    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        if offset + chunk_len > total_len:
            raise ValueError("Truncated GLB chunk")
        chunk_bytes = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == _GLB_CHUNK_JSON and gltf_json is None:
            gltf_json = json.loads(chunk_bytes.decode("utf-8"))
        elif chunk_type == _GLB_CHUNK_BIN and not bin_data:
            bin_data = chunk_bytes

    if gltf_json is None:
        raise ValueError("GLB missing JSON chunk")
    meshes = gltf_json.get("meshes") or []
    if not meshes:
        raise ValueError("GLB contains zero meshes")

    # Resolve world transform per mesh index from nodes (fallback to identity)
    mesh_transforms: dict[int, list[np.ndarray]] = {}
    nodes = gltf_json.get("nodes") or []
    if nodes:
        child_set = {c for n in nodes for c in (n.get("children") or [])}
        roots = [i for i in range(len(nodes)) if i not in child_set]

        def _walk(nid: int, parent_m: np.ndarray, depth: int) -> None:
            if depth > 64 or not (0 <= nid < len(nodes)):
                return
            nd = nodes[nid]
            cur_m = parent_m @ _node_local_matrix(nd)
            if "mesh" in nd:
                mesh_transforms.setdefault(int(nd["mesh"]), []).append(cur_m)
            for cid in nd.get("children") or []:
                _walk(int(cid), cur_m, depth + 1)

        for r in roots:
            _walk(r, np.eye(4, dtype=np.float64), 0)

    all_v: list[np.ndarray] = []
    all_n: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    has_all_normals = True
    has_all_colors = True
    v_offset = 0

    for m_idx, mesh_def in enumerate(meshes):
        xforms = mesh_transforms.get(m_idx) or [np.eye(4, dtype=np.float64)]
        for xf in xforms:
            rot3 = xf[:3, :3]
            trans3 = xf[:3, 3]
            try:
                norm_mat = np.linalg.inv(rot3).T
            except np.linalg.LinAlgError:
                norm_mat = rot3
            for prim in mesh_def.get("primitives") or []:
                mode = int(prim.get("mode", 4))
                if mode != 4:  # TRIANGLES
                    continue
                attrs = prim.get("attributes") or {}
                if "POSITION" not in attrs:
                    continue
                pos = _check_finite_array(_gltf_read_accessor(gltf_json, bin_data, int(attrs["POSITION"])), "GLB POSITION")
                pos = pos.reshape(-1, 3)
                pos_w = (pos.astype(np.float64) @ rot3.T + trans3[None, :]).astype(np.float32)
                n_v_p = int(pos_w.shape[0])
                if v_offset + n_v_p > MAX_3D_VERTICES:
                    raise ValueError(f"GLB vertex count exceeds limit {MAX_3D_VERTICES}")

                if "indices" in prim:
                    idx_arr = _gltf_read_accessor(gltf_json, bin_data, int(prim["indices"])).astype(np.int32).reshape(-1)
                    if (idx_arr.size % 3) != 0:
                        raise ValueError("GLB triangle indices not divisible by 3")
                    f_p = idx_arr.reshape(-1, 3) + v_offset
                else:
                    n_tri = n_v_p // 3
                    f_p = np.arange(n_tri * 3, dtype=np.int32).reshape(n_tri, 3) + v_offset

                if "NORMAL" in attrs:
                    nrm = _check_finite_array(_gltf_read_accessor(gltf_json, bin_data, int(attrs["NORMAL"])), "GLB NORMAL")
                    nrm_w = (nrm.reshape(-1, 3).astype(np.float64) @ norm_mat.T).astype(np.float32)
                    nl = np.linalg.norm(nrm_w, axis=-1, keepdims=True)
                    nrm_w = np.where(nl > 1e-8, nrm_w / np.maximum(nl, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
                    all_n.append(nrm_w)
                else:
                    has_all_normals = False
                    all_n.append(compute_vertex_normals(pos_w, f_p - v_offset))

                if "COLOR_0" in attrs:
                    col = _gltf_read_accessor(gltf_json, bin_data, int(attrs["COLOR_0"])).astype(np.float32)
                    if col.ndim == 2 and col.shape[1] >= 3:
                        if float(col[:, :3].max()) > 1.0:
                            col = col / 255.0
                        all_c.append(np.clip(_check_finite_array(col[:, :3], "GLB COLOR_0"), 0.0, 1.0))
                    else:
                        has_all_colors = False
                else:
                    has_all_colors = False

                all_v.append(pos_w)
                all_f.append(f_p)
                v_offset += n_v_p

    if not all_v:
        raise ValueError("GLB contains zero triangle primitives")

    verts = np.concatenate(all_v, axis=0)
    faces = np.concatenate(all_f, axis=0)
    norms = np.concatenate(all_n, axis=0) if has_all_normals else compute_vertex_normals(verts, faces)
    colors = np.concatenate(all_c, axis=0) if (has_all_colors and len(all_c) == len(all_v)) else None
    return Mesh3D(
        vertices=verts,
        faces=faces,
        normals=norms,
        colors=colors,
        format_hint="glb",
        metadata={
            "gltf_asset": gltf_json.get("asset", {}),
            "material_count": len(gltf_json.get("materials") or []),
            "mesh_count": len(meshes),
        },
    )


def detect_3d_format(raw: bytes, *, filename: str = "", format_hint: str = "") -> str:
    """Detect 3D asset container format from authoritative magic bytes, format hint, or extension."""
    if raw[:4] == _GLB_MAGIC:
        return "glb"
    if raw[:3] == b"ply" and (len(raw) >= 4 and raw[3:4] in (b"\n", b"\r")):
        return "ply"
    if len(raw) >= 84:
        tri_count = struct.unpack_from("<I", raw, 80)[0]
        if tri_count > 0 and (84 + int(tri_count) * 50) == len(raw):
            return "stl"
    head = raw[:512].decode("ascii", errors="ignore").lstrip().lower()
    if head.startswith("solid") and "facet normal" in raw[:4096].decode("ascii", errors="ignore").lower():
        return "stl"
    hint = str(format_hint or "").strip().lower().lstrip(".")
    if hint in SUPPORTED_3D_FORMATS:
        return hint
    ext = Path(filename).suffix.lower().lstrip(".") if filename else ""
    if ext in SUPPORTED_3D_FORMATS:
        return ext
    # Heuristic fallback for Wavefront OBJ text
    if "\nv " in ("\n" + head) or head.startswith("v "):
        return "obj"
    raise ValueError(f"Unsupported or unrecognized 3D format (supported: {SUPPORTED_3D_FORMATS})")


def parse_3d_bytes(
    raw: bytes,
    *,
    filename: str = "",
    format_hint: str = "",
    num_sample_points: int = 1024,
    seed: int = 2026,
) -> Parsed3DAsset:
    """Parse `.obj`, `.stl` (ASCII/binary), `.ply` (mesh/splat), or `.glb` -> normalized `(N, 6)` + exact stats."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
        raise ValueError("3D payload must be non-empty bytes")
    data = bytes(raw)
    fmt = detect_3d_format(data, filename=filename, format_hint=format_hint)

    mesh: Mesh3D | None = None
    splats: GaussianSplatCloud | None = None
    if fmt == "obj":
        mesh = parse_obj_bytes(data)
    elif fmt == "stl":
        mesh = parse_stl_bytes(data)
    elif fmt == "ply":
        mesh, splats = parse_ply_bytes(data)
    elif fmt == "glb":
        mesh = parse_glb_bytes(data)
    else:
        raise ValueError(f"Unsupported 3D format {fmt!r}")

    assert mesh is not None
    stats = compute_geometry_stats(
        vertices=mesh.vertices,
        faces=mesh.faces,
        normals=mesh.normals,
        colors=mesh.colors,
        splats=splats,
        source_format=fmt,
    )
    pts6, norm_meta = normalize_and_sample_points(
        vertices=mesh.vertices,
        normals=mesh.normals,
        faces=mesh.faces,
        num_points=num_sample_points,
        seed=seed,
    )
    return Parsed3DAsset(
        points_normals=pts6,
        stats=stats,
        mesh=mesh,
        splats=splats,
        normalization=norm_meta,
    )


def parse_3d_file(
    path: str | Path,
    *,
    num_sample_points: int = 1024,
    seed: int = 2026,
) -> Parsed3DAsset:
    """Read and parse a `.obj`, `.stl`, `.ply`, or `.glb` file from disk."""
    p = Path(path)
    raw = p.read_bytes()
    return parse_3d_bytes(raw, filename=p.name, num_sample_points=num_sample_points, seed=seed)


# =============================================================================
# 4. Conformal Geometry Extraction: Marching Tetrahedra & Geodesic Icosphere
# =============================================================================
# 6 positively-oriented Kuhn tetrahedra partitioning unit cube [0,1]^3 with
# identical face diagonals on opposite cube faces -> 100% globally watertight!
_KUHN_TETS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 3, 7),
    (0, 1, 7, 5),
    (0, 2, 7, 3),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 7, 6),
)

_CUBE_CORNER_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),  # 0
    (1, 0, 0),  # 1
    (0, 1, 0),  # 2
    (1, 1, 0),  # 3
    (0, 0, 1),  # 4
    (1, 0, 1),  # 5
    (0, 1, 1),  # 6
    (1, 1, 1),  # 7
)

# Signed-orientation triangle templates for each 4-bit inside mask (bit i = 1 iff corner i is inside: sdf < iso).
# Every corner tuple is ordered so (p1-p0) x (p2-p0) points STRICTLY from inside (sdf < 0) to outside (sdf > 0)
# for any positively-oriented tetrahedron (v0, v1, v2, v3) with det([v1-v0, v2-v0, v3-v0]) > 0!
_TET_CASES: dict[int, tuple[tuple[tuple[int, int], tuple[int, int], tuple[int, int]], ...]] = {}


def _init_tet_cases() -> None:
    # Reference positively-oriented simplex in R^3: v0=(0,0,0), v1=(1,0,0), v2=(0,1,0), v3=(0,0,1)
    ref = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    def _orient_tri(
        e_a: tuple[int, int],
        e_b: tuple[int, int],
        e_c: tuple[int, int],
        outward_dir: np.ndarray,
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        pa = 0.5 * (ref[e_a[0]] + ref[e_a[1]])
        pb = 0.5 * (ref[e_b[0]] + ref[e_b[1]])
        pc = 0.5 * (ref[e_c[0]] + ref[e_c[1]])
        n = np.cross(pb - pa, pc - pa)
        if float(np.dot(n, outward_dir)) >= 0.0:
            return (e_a, e_b, e_c)
        return (e_a, e_c, e_b)

    for mask in range(16):
        ins = [i for i in range(4) if (mask >> i) & 1]
        outs = [i for i in range(4) if not ((mask >> i) & 1)]
        if len(ins) == 0 or len(outs) == 0:
            _TET_CASES[mask] = ()
            continue
        outward = ref[outs].mean(axis=0) - ref[ins].mean(axis=0)
        if len(ins) == 1:
            a = ins[0]
            b, c, d = outs
            _TET_CASES[mask] = (_orient_tri((a, b), (a, c), (a, d), outward),)
        elif len(ins) == 3:
            a = outs[0]
            b, c, d = ins
            _TET_CASES[mask] = (_orient_tri((a, b), (a, c), (a, d), outward),)
        else:
            # 2 inside (a, b), 2 outside (c, d): quad vertices (ac, ad, bd, bc) split cleanly along diagonal (ac, bd)
            a, b = ins
            c, d = outs
            t1 = _orient_tri((a, c), (a, d), (b, d), outward)
            t2 = _orient_tri((a, c), (b, d), (b, c), outward)
            _TET_CASES[mask] = (t1, t2)


_init_tet_cases()


def marching_tetrahedra(
    sdf_grid: np.ndarray,
    *,
    bounds: tuple[float, float] = (-1.15, 1.15),
    iso_level: float = 0.0,
    color_grid: np.ndarray | None = None,
) -> Mesh3D:
    """Extract a guaranteed crack-free, outward-oriented manifold `Mesh3D` via 6-tet Kuhn Marching Tetrahedra."""
    grid = _check_finite_array(sdf_grid, "sdf_grid")
    if grid.ndim != 3:
        raise ValueError(f"Expected 3D sdf_grid (Gx, Gy, Gz), got {grid.shape}")
    gx, gy, gz = (int(x) for x in grid.shape)
    if min(gx, gy, gz) < 2:
        raise ValueError(f"sdf_grid dims must be >= 2, got {grid.shape}")
    if color_grid is not None:
        cgrid = _check_finite_array(color_grid, "color_grid")
        if cgrid.shape != (gx, gy, gz, 3):
            raise ValueError(f"color_grid shape {cgrid.shape} != {(gx, gy, gz, 3)}")
    else:
        cgrid = None

    lo, hi = float(bounds[0]), float(bounds[1])
    xs = np.linspace(lo, hi, gx, dtype=np.float64)
    ys = np.linspace(lo, hi, gy, dtype=np.float64)
    zs = np.linspace(lo, hi, gz, dtype=np.float64)
    # Exact symbolic perturbation eliminates exact-zero corners -> zero degenerate triangles!
    vals = grid.astype(np.float64) - float(iso_level)
    vals = np.where(vals == 0.0, 1e-7, vals)

    # Precompute 3D grid coordinates flattened by g_idx = (ix * gy + iy) * gz + iz
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords_flat = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    vals_flat = vals.reshape(-1)
    colors_flat = cgrid.reshape(-1, 3).astype(np.float64) if cgrid is not None else None

    # Build all cube corner indices in one vectorized pass: shape (N_cubes, 8)
    ix = np.arange(gx - 1, dtype=np.int64)
    iy = np.arange(gy - 1, dtype=np.int64)
    iz = np.arange(gz - 1, dtype=np.int64)
    cx, cy, cz = np.meshgrid(ix, iy, iz, indexing="ij")
    cx_f = cx.ravel()
    cy_f = cy.ravel()
    cz_f = cz.ravel()

    corners = np.empty((cx_f.size, 8), dtype=np.int64)
    for ci, (dx, dy, dz) in enumerate(_CUBE_CORNER_OFFSETS):
        corners[:, ci] = ((cx_f + dx) * gy + (cy_f + dy)) * gz + (cz_f + dz)

    # Expand into all 6*N_cubes tetrahedra: shape (N_tets, 4)
    tet_idx = np.concatenate([corners[:, list(t)] for t in _KUHN_TETS], axis=0)
    tet_vals = vals_flat[tet_idx]  # (N_tets, 4)
    inside = tet_vals < 0.0
    masks = (
        inside[:, 0].astype(np.int32)
        | (inside[:, 1].astype(np.int32) << 1)
        | (inside[:, 2].astype(np.int32) << 2)
        | (inside[:, 3].astype(np.int32) << 3)
    )

    active = (masks != 0) & (masks != 15)
    if not bool(active.any()):
        raise ValueError("Marching Tetrahedra found empty isosurface (all grid values share the same sign)")

    act_tets = tet_idx[active]
    act_masks = masks[active]

    # Collect all triangle edges (u, v) canonicalized as (min(u, v), max(u, v))
    tri_edge_a: list[np.ndarray] = []
    tri_edge_b: list[np.ndarray] = []
    tri_edge_c: list[np.ndarray] = []

    for m_val in range(1, 15):
        sel = act_masks == m_val
        if not bool(sel.any()):
            continue
        sub = act_tets[sel]  # (M, 4)
        for e0, e1, e2 in _TET_CASES[m_val]:
            tri_edge_a.append(sub[:, [e0[0], e0[1]]])
            tri_edge_b.append(sub[:, [e1[0], e1[1]]])
            tri_edge_c.append(sub[:, [e2[0], e2[1]]])

    ea = np.concatenate(tri_edge_a, axis=0)
    eb = np.concatenate(tri_edge_b, axis=0)
    ec = np.concatenate(tri_edge_c, axis=0)
    n_tris = int(ea.shape[0])

    # Canonicalize undirected edge endpoints -> unique mesh vertices
    all_edges = np.concatenate([ea, eb, ec], axis=0)  # (3*T, 2)
    u = np.minimum(all_edges[:, 0], all_edges[:, 1])
    v = np.maximum(all_edges[:, 0], all_edges[:, 1])
    stride = np.int64(gx * gy * gz)
    edge_keys = u * stride + v
    uniq_keys, first_pos, inv = np.unique(edge_keys, return_index=True, return_inverse=True)

    uu = u[first_pos]
    vv = v[first_pos]
    va = vals_flat[uu]
    vb = vals_flat[vv]
    denom = vb - va
    t_interp = np.clip(-va / np.where(np.abs(denom) > 1e-12, denom, 1e-12), 1e-5, 1.0 - 1e-5)[:, None]
    verts = ((1.0 - t_interp) * coords_flat[uu] + t_interp * coords_flat[vv]).astype(np.float32)
    v_cols = (
        np.clip((1.0 - t_interp) * colors_flat[uu] + t_interp * colors_flat[vv], 0.0, 1.0).astype(np.float32)
        if colors_flat is not None
        else None
    )

    faces = np.stack([inv[:n_tris], inv[n_tris : 2 * n_tris], inv[2 * n_tris :]], axis=-1).astype(np.int32)
    norms = compute_vertex_normals(verts, faces)
    return Mesh3D(
        vertices=verts,
        faces=faces,
        normals=norms,
        colors=v_cols,
        format_hint="marching_tetrahedra",
        metadata={"grid_res": [gx, gy, gz], "iso_level": float(iso_level), "unique_edges": int(uniq_keys.size)},
    )


def build_icosphere(subdiv: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Build an exact unit-sphere geodesic icosphere (guaranteed closed manifold, Euler V-E+F == 2)."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_v = np.array([
        [-1.0,  phi, 0.0], [ 1.0,  phi, 0.0], [-1.0, -phi, 0.0], [ 1.0, -phi, 0.0],
        [0.0, -1.0,  phi], [0.0,  1.0,  phi], [0.0, -1.0, -phi], [0.0,  1.0, -phi],
        [ phi, 0.0, -1.0], [ phi, 0.0,  1.0], [-phi, 0.0, -1.0], [-phi, 0.0,  1.0],
    ], dtype=np.float64)
    verts = raw_v / np.linalg.norm(raw_v, axis=-1, keepdims=True)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)

    for _ in range(max(0, min(5, int(subdiv)))):
        v_list = verts.tolist()
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            m = np.array(v_list[a], dtype=np.float64) + np.array(v_list[b], dtype=np.float64)
            m = m / max(1e-12, float(np.linalg.norm(m)))
            idx = len(v_list)
            v_list.append(m.tolist())
            mid_cache[key] = idx
            return idx

        new_faces: list[tuple[int, int, int]] = []
        for i0, i1, i2 in faces.tolist():
            a = _mid(i0, i1)
            b = _mid(i1, i2)
            c = _mid(i2, i0)
            new_faces.append((i0, a, c))
            new_faces.append((i1, b, a))
            new_faces.append((i2, c, b))
            new_faces.append((a, b, c))
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)

    return verts.astype(np.float32), faces


# =============================================================================
# 5. Zero-Dependency Standard 3D Exporters (.obj, .glb, .stl, .ply)
# =============================================================================
def export_mesh_obj(mesh: Mesh3D, *, name: str = "helix_omni_3d") -> bytes:
    """Export `Mesh3D` to standard Wavefront `.obj` bytes (positions, optional RGB, normals, faces)."""
    verts = _check_finite_array(mesh.vertices, "OBJ export vertices").reshape(-1, 3)
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    norms = (
        _check_finite_array(mesh.normals, "OBJ export normals").reshape(-1, 3)
        if mesh.normals is not None and mesh.normals.shape == verts.shape
        else compute_vertex_normals(verts, faces)
    )
    cols = (
        np.clip(_check_finite_array(mesh.colors, "OBJ export colors").reshape(-1, 3), 0.0, 1.0)
        if mesh.colors is not None and mesh.colors.shape == verts.shape
        else None
    )
    lines = [
        f"# HELIX {VERSION}",
        f"o {name}",
    ]
    if cols is not None:
        for v, c in zip(verts, cols):
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
    else:
        for v in verts:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for n in norms:
        lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    for f in faces:
        i0, i1, i2 = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        lines.append(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def export_mesh_stl(mesh: Mesh3D, *, binary: bool = True, name: str = "helix_omni_3d") -> bytes:
    """Export `Mesh3D` to standard binary (50B/tri) or ASCII `.stl` bytes."""
    verts = _check_finite_array(mesh.vertices, "STL export vertices").reshape(-1, 3)
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    n_f = int(faces.shape[0])
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=-1, keepdims=True)
    fn_unit = np.where(fl > 1e-12, fn / np.maximum(fl, 1e-12), np.array([[0.0, 1.0, 0.0]], dtype=np.float32)).astype(np.float32)

    if binary:
        header = f"HELIX {VERSION} {name}".encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
        rec_dtype = np.dtype([
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ])
        recs = np.zeros((n_f,), dtype=rec_dtype)
        recs["normal"] = fn_unit
        recs["v0"] = v0.astype("<f4")
        recs["v1"] = v1.astype("<f4")
        recs["v2"] = v2.astype("<f4")
        return header + struct.pack("<I", n_f) + recs.tobytes()

    lines = [f"solid {name}"]
    for i in range(n_f):
        n = fn_unit[i]
        a, b, c = v0[i], v1[i], v2[i]
        lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        lines.append("    outer loop")
        lines.append(f"      vertex {a[0]:.6f} {a[1]:.6f} {a[2]:.6f}")
        lines.append(f"      vertex {b[0]:.6f} {b[1]:.6f} {b[2]:.6f}")
        lines.append(f"      vertex {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    return ("\n".join(lines) + "\n").encode("ascii")


def export_mesh_glb(
    mesh: Mesh3D,
    *,
    name: str = "helix_omni_3d",
    base_color_factor: tuple[float, float, float, float] = (0.72, 0.80, 0.94, 1.0),
    metallic_factor: float = 0.15,
    roughness_factor: float = 0.45,
) -> bytes:
    """Export `Mesh3D` to spec-compliant glTF 2.0 binary `.glb` (positions, normals, optional COLOR_0, indices, PBR)."""
    verts = np.ascontiguousarray(_check_finite_array(mesh.vertices, "GLB export vertices").reshape(-1, 3), dtype="<f4")
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    n_v = int(verts.shape[0])
    n_f = int(faces.shape[0])
    if n_v == 0 or n_f == 0:
        raise ValueError("Cannot export empty mesh to GLB")
    if int(faces.min()) < 0 or int(faces.max()) >= n_v:
        raise ValueError("GLB export face indices out of range")

    norms = (
        np.ascontiguousarray(_check_finite_array(mesh.normals, "GLB export normals").reshape(-1, 3), dtype="<f4")
        if mesh.normals is not None and mesh.normals.shape == (n_v, 3)
        else np.ascontiguousarray(compute_vertex_normals(verts, faces), dtype="<f4")
    )
    # Ensure strict unit length for glTF 2.0 validator compliance
    nl = np.linalg.norm(norms, axis=-1, keepdims=True)
    norms = np.ascontiguousarray(
        np.where(nl > 1e-8, norms / np.maximum(nl, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32)),
        dtype="<f4",
    )

    cols = (
        np.ascontiguousarray(
            np.clip(_check_finite_array(mesh.colors, "GLB export colors").reshape(-1, 3), 0.0, 1.0),
            dtype="<f4",
        )
        if mesh.colors is not None and mesh.colors.shape == (n_v, 3)
        else None
    )

    # Compact UNSIGNED_SHORT indices when V <= 65535 (standard glTF optimization), else UNSIGNED_INT
    if n_v <= 65535:
        idx_bytes = np.ascontiguousarray(faces.reshape(-1), dtype="<u2").tobytes()
        idx_comp_type = 5123
    else:
        idx_bytes = np.ascontiguousarray(faces.reshape(-1), dtype="<u4").tobytes()
        idx_comp_type = 5125

    pos_bytes = verts.tobytes()
    nrm_bytes = norms.tobytes()

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def _append_view(blob: bytes, target: int) -> int:
        # 4-byte alignment required by glTF 2.0 spec
        pad = (4 - (len(bin_buf) % 4)) % 4
        if pad:
            bin_buf.extend(b"\x00" * pad)
        off = len(bin_buf)
        bin_buf.extend(blob)
        bv_id = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": len(blob),
            "target": target,
        })
        return bv_id

    # Accessor 0: POSITION (required min/max!)
    bv_pos = _append_view(pos_bytes, 34962)
    pos_min = [float(x) for x in verts.min(axis=0)]
    pos_max = [float(x) for x in verts.max(axis=0)]
    acc_pos = len(accessors)
    accessors.append({
        "bufferView": bv_pos,
        "componentType": 5126,
        "count": n_v,
        "type": "VEC3",
        "min": pos_min,
        "max": pos_max,
    })

    # Accessor 1: NORMAL
    bv_nrm = _append_view(nrm_bytes, 34962)
    acc_nrm = len(accessors)
    accessors.append({
        "bufferView": bv_nrm,
        "componentType": 5126,
        "count": n_v,
        "type": "VEC3",
    })

    prim_attrs: dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_nrm}

    # Optional Accessor 2: COLOR_0 (linear RGB VEC3)
    if cols is not None:
        bv_col = _append_view(cols.tobytes(), 34962)
        acc_col = len(accessors)
        accessors.append({
            "bufferView": bv_col,
            "componentType": 5126,
            "count": n_v,
            "type": "VEC3",
        })
        prim_attrs["COLOR_0"] = acc_col

    # Accessor: indices
    bv_idx = _append_view(idx_bytes, 34963)
    acc_idx = len(accessors)
    accessors.append({
        "bufferView": bv_idx,
        "componentType": idx_comp_type,
        "count": n_f * 3,
        "type": "SCALAR",
    })

    # Pad BIN chunk to 4-byte boundary with zero bytes
    bin_pad = (4 - (len(bin_buf) % 4)) % 4
    if bin_pad:
        bin_buf.extend(b"\x00" * bin_pad)

    bcf = [float(max(0.0, min(1.0, x))) for x in base_color_factor]
    gltf_doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": f"HELIX-{VERSION}"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": str(name)}],
        "materials": [
            {
                "name": f"{name}_pbr",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0] if cols is not None else bcf,
                    "metallicFactor": float(max(0.0, min(1.0, metallic_factor))),
                    "roughnessFactor": float(max(0.0, min(1.0, roughness_factor))),
                },
                "doubleSided": False,
            }
        ],
        "meshes": [
            {
                "name": str(name),
                "primitives": [
                    {
                        "attributes": prim_attrs,
                        "indices": acc_idx,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    json_raw = json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    json_pad = (4 - (len(json_raw) % 4)) % 4
    json_chunk = json_raw + (b" " * json_pad)

    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_buf)
    out = bytearray()
    out.extend(struct.pack("<4sII", _GLB_MAGIC, _GLB_VERSION, total_len))
    out.extend(struct.pack("<II", len(json_chunk), _GLB_CHUNK_JSON))
    out.extend(json_chunk)
    out.extend(struct.pack("<II", len(bin_buf), _GLB_CHUNK_BIN))
    out.extend(bin_buf)
    return bytes(out)


def export_splat_ply(splats: GaussianSplatCloud, *, binary: bool = True) -> bytes:
    """Export `GaussianSplatCloud` to canonical 3D Gaussian Splatting `.ply` (binary little-endian or ASCII)."""
    pos = _check_finite_array(splats.positions, "splat positions").reshape(-1, 3)
    k = int(pos.shape[0])
    if k == 0:
        raise ValueError("Cannot export empty GaussianSplatCloud")
    nrm = _check_finite_array(splats.normals, "splat normals").reshape(k, 3)
    scl = np.clip(_check_finite_array(splats.scales, "splat scales").reshape(k, 3), 1e-5, 10.0)
    rot = _check_finite_array(splats.rotations, "splat rotations").reshape(k, 4)
    r_len = np.linalg.norm(rot, axis=-1, keepdims=True)
    rot = np.where(r_len > 1e-8, rot / np.maximum(r_len, 1e-8), np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    opa = np.clip(_check_finite_array(splats.opacities, "splat opacities").reshape(k), 1e-4, 1.0 - 1e-4)
    col = np.clip(_check_finite_array(splats.colors, "splat colors").reshape(k, 3), 0.0, 1.0)

    # Convert to canonical 3DGS storage domain: SH DC, logit opacity, log scale
    f_dc = (col - 0.5) / _SH_C0
    op_logit = np.log(opa / (1.0 - opa))
    log_scl = np.log(scl)

    props = (
        "x", "y", "z",
        "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    )
    fmt_line = "format binary_little_endian 1.0" if binary else "format ascii 1.0"
    header = [
        "ply",
        fmt_line,
        f"comment HELIX {VERSION}",
        f"element vertex {k}",
        *(f"property float {p}" for p in props),
        "end_header",
    ]
    header_bytes = ("\n".join(header) + "\n").encode("ascii")

    table = np.concatenate(
        [pos, nrm, f_dc, op_logit[:, None], log_scl, rot],
        axis=-1,
    ).astype("<f4")

    if binary:
        return header_bytes + np.ascontiguousarray(table).tobytes()

    rows = [" ".join(f"{float(v):.6f}" for v in row) for row in table]
    return header_bytes + ("\n".join(rows) + "\n").encode("ascii")


# =============================================================================
# 6. Lazy PyTorch Neural 3D Cortical Lobes (ZERO torch imported at module load!)
# =============================================================================
_TORCH_3D_MODULES: dict[str, type] | None = None


def _load_torch_3d_modules() -> dict[str, type]:
    global _TORCH_3D_MODULES
    if _TORCH_3D_MODULES is not None:
        return _TORCH_3D_MODULES

    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    class Omni3DPointMeshEncoder(nn.Module):
        """3D Intake Cortical Encoder: `(B, N, 6)` `[x,y,z,nx,ny,nz]` -> `(B, T_3d, d_model)` shared Omni tokens.

        Uses multi-band 3D Fourier positional encoding + Perceiver-style cross-attention pooling
        over learnable cortical query tokens + global geometric max/mean summary fusion.
        """

        def __init__(
            self,
            d_model: int = 256,
            *,
            hidden_dim: int = 160,
            num_tokens: int = 32,
            fourier_bands: int = 6,
            num_heads: int = 4,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.hidden_dim = int(hidden_dim)
            self.num_tokens = max(1, int(num_tokens))
            self.fourier_bands = max(1, int(fourier_bands))
            in_dim = 6 + 6 * self.fourier_bands

            freqs = (2.0 ** torch.arange(self.fourier_bands, dtype=torch.float32)) * math.pi
            self.register_buffer("fourier_freqs", freqs, persistent=False)

            self.point_mlp = nn.Sequential(
                nn.Linear(in_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
            )
            self.cortical_queries = nn.Parameter(torch.randn(1, self.num_tokens, self.hidden_dim) * 0.02)
            eff_heads = max(1, min(int(num_heads), self.hidden_dim))
            while self.hidden_dim % eff_heads != 0 and eff_heads > 1:
                eff_heads -= 1
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=self.hidden_dim,
                num_heads=eff_heads,
                batch_first=True,
            )
            self.post_norm = nn.LayerNorm(self.hidden_dim)
            self.global_fuse = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
            self.out_proj = nn.Linear(self.hidden_dim, self.d_model)

        @staticmethod
        def parse_bytes(
            raw: bytes,
            *,
            filename: str = "",
            format_hint: str = "",
            num_sample_points: int = 1024,
            seed: int = 2026,
        ) -> Parsed3DAsset:
            """Parse `.obj`/`.stl`/`.ply`/`.glb` bytes into normalized `(N, 6)` + geometric stats."""
            return parse_3d_bytes(
                raw, filename=filename, format_hint=format_hint, num_sample_points=num_sample_points, seed=seed
            )

        @staticmethod
        def parse_file(
            path: str | Path,
            *,
            num_sample_points: int = 1024,
            seed: int = 2026,
        ) -> Parsed3DAsset:
            """Parse `.obj`/`.stl`/`.ply`/`.glb` file from disk into normalized `(N, 6)` + geometric stats."""
            return parse_3d_file(path, num_sample_points=num_sample_points, seed=seed)

        def _fourier_encode(self, pts6: torch.Tensor) -> torch.Tensor:
            xyz = pts6[..., :3]  # (B, N, 3)
            # (B, N, 3, F)
            angles = xyz.unsqueeze(-1) * self.fourier_freqs.to(device=xyz.device, dtype=xyz.dtype).view(1, 1, 1, -1)
            feats = torch.cat(
                [pts6, torch.sin(angles).reshape(*pts6.shape[:-1], -1), torch.cos(angles).reshape(*pts6.shape[:-1], -1)],
                dim=-1,
            )
            return feats

        def forward(self, points_normals: torch.Tensor) -> torch.Tensor:
            """Encode `(N, 6)` or `(B, N, 6)` normalized points+normals -> `(B, T_3d, d_model)`."""
            squeeze_b = False
            x = points_normals
            if x.ndim == 2:
                x = x.unsqueeze(0)
                squeeze_b = True
            if x.ndim != 3 or int(x.shape[-1]) != 6:
                raise ValueError(f"Expected points_normals of shape (B, N, 6) or (N, 6), got {tuple(points_normals.shape)}")
            dev = self.out_proj.weight.device
            dtype = self.out_proj.weight.dtype
            x = x.to(device=dev, dtype=dtype)
            if not bool(torch.isfinite(x).all().item()):
                raise ValueError("points_normals contains NaN or Inf")

            p_feat = self.point_mlp(self._fourier_encode(x))  # (B, N, H)
            b_sz = int(p_feat.shape[0])
            q = self.cortical_queries.to(dtype=dtype).expand(b_sz, -1, -1)  # (B, T, H)
            attn_out, _ = self.cross_attn(q, p_feat, p_feat, need_weights=False)
            g_pool = 0.5 * (p_feat.mean(dim=1, keepdim=True) + p_feat.amax(dim=1, keepdim=True))
            fused = self.post_norm(q + attn_out + self.global_fuse(torch.cat([attn_out, g_pool.expand_as(attn_out)], dim=-1)))
            tokens = self.out_proj(fused)
            return tokens[0] if squeeze_b else tokens

        def encode_asset(self, asset: Parsed3DAsset) -> tuple[torch.Tensor, Geometry3DStats]:
            """Encode a `Parsed3DAsset` directly into `(1, T_3d, d_model)` cortical tokens + stats."""
            pts_t = torch.from_numpy(asset.points_normals).unsqueeze(0)
            return self.forward(pts_t), asset.stats

    class Omni3DTriplaneGenerator(nn.Module):
        """Compact Neural Triplane + SDF / Marching-Tetrahedra + 3D Gaussian Splat Generator (`< 20 MB` in E8!).

        Driven directly by the ONE Omni Brain's shared hidden state `h` (`(B, d_model)` or `(B, T, d_model)`):
          - Decodes 3 orthogonal feature planes `(T_xy, T_xz, T_yz)` of shape `(B, 3, C_tri, R, R)`
          - Evaluates continuous neural SDF `f(p) = (||p||_2 - r_0) + 0.36 * tanh(delta_sdf(p))` + RGB field
            guaranteed negative at the origin and positive on the bounding cube -> 100% closed watertight
            manifold meshes extracted via Kuhn Marching Tetrahedra (or displaced geodesic icosphere!)
          - Decodes a coherent `GaussianSplatCloud` directly coupled to the Triplane representation!
        """

        def __init__(
            self,
            d_model: int = 256,
            *,
            cond_dim: int = 160,
            triplane_res: int = 32,
            triplane_channels: int = 24,
            sdf_hidden: int = 64,
            num_splats: int = 256,
            iso_grid_res: int = 16,
            icosphere_subdiv: int = 2,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.cond_dim = int(cond_dim)
            self.triplane_res = max(8, int(triplane_res))
            self.triplane_channels = max(8, int(triplane_channels))
            self.sdf_hidden = max(16, int(sdf_hidden))
            self.num_splats = max(16, int(num_splats))
            self.iso_grid_res = max(8, int(iso_grid_res))
            self.icosphere_subdiv = max(1, min(4, int(icosphere_subdiv)))

            self.cond_proj = nn.Sequential(
                nn.Linear(self.d_model, self.cond_dim),
                nn.SiLU(),
                nn.LayerNorm(self.cond_dim),
            )
            # Generate 3 orthogonal 4x4 seeds -> upsample to 32x32 feature planes
            self.seed_ch = 32
            self.tri_seed = nn.Linear(self.cond_dim, 3 * self.seed_ch * 4 * 4)
            self.tri_up = nn.Sequential(
                nn.ConvTranspose2d(self.seed_ch, 24, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(24, self.triplane_channels, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(self.triplane_channels, self.triplane_channels, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(self.triplane_channels, self.triplane_channels, kernel_size=3, padding=1),
            )

            # Continuous Triplane SDF + RGB decoder MLP (sum + product feature fusion + raw xyz)
            mlp_in = self.triplane_channels * 2 + 3
            self.field_mlp = nn.Sequential(
                nn.Linear(mlp_in, self.sdf_hidden),
                nn.SiLU(),
                nn.Linear(self.sdf_hidden, self.sdf_hidden),
                nn.SiLU(),
                nn.Linear(self.sdf_hidden, 4),  # [delta_sdf, r_logit, g_logit, b_logit]
            )

            # Native 3D Gaussian Splat decoder coupled to brain latent + triplane query
            self.splat_queries = nn.Parameter(torch.randn(1, self.num_splats, 16) * 0.25)
            self.splat_mlp = nn.Sequential(
                nn.Linear(self.cond_dim + 16, self.sdf_hidden),
                nn.SiLU(),
                nn.Linear(self.sdf_hidden, 14),  # pos(3), scale_raw(3), rot(4), opacity_logit(1), rgb_logit(3)
            )

        def decode_triplanes(
            self,
            h: torch.Tensor,
            *,
            temperature: float = 0.0,
            guidance: float = 1.0,
            seed: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Map brain hidden state `h` -> `(triplanes[B, 3, C, R, R], cond[B, cond_dim])`."""
            pooled = h.mean(dim=1) if h.ndim == 3 else (h.unsqueeze(0) if h.ndim == 1 else h)
            b_sz = int(pooled.shape[0])
            dev = self.tri_seed.weight.device
            dtype = self.tri_seed.weight.dtype
            cond = self.cond_proj(pooled.to(device=dev, dtype=dtype))
            g_scale = max(0.25, min(3.0, float(guidance)))
            cond = cond * g_scale
            if float(temperature) > 0.0 and not self.training:
                gen = torch.Generator(device="cpu")
                if seed is not None:
                    gen.manual_seed(int(seed))
                noise = torch.randn(cond.shape, generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)
                cond = cond + noise * (0.08 * float(temperature))

            seeds = self.tri_seed(cond).view(b_sz * 3, self.seed_ch, 4, 4)
            planes = self.tri_up(seeds)
            if planes.shape[-1] != self.triplane_res or planes.shape[-2] != self.triplane_res:
                planes = F.interpolate(
                    planes, size=(self.triplane_res, self.triplane_res), mode="bilinear", align_corners=True
                )
            triplanes = planes.view(b_sz, 3, self.triplane_channels, self.triplane_res, self.triplane_res)
            return triplanes, cond

        def query_triplane(
            self,
            triplanes: torch.Tensor,
            coords: torch.Tensor,
            *,
            base_radius: float = 0.72,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Evaluate continuous neural SDF `(B, M)` and RGB `(B, M, 3)` at 3D points `coords (B, M, 3)`."""
            b_sz, m_pts, _ = coords.shape
            c_norm = coords.clamp(-1.0, 1.0)
            # Sample XY, XZ, YZ planes cleanly via F.grid_sample
            g_xy = c_norm[..., [0, 1]].view(b_sz, 1, m_pts, 2)
            g_xz = c_norm[..., [0, 2]].view(b_sz, 1, m_pts, 2)
            g_yz = c_norm[..., [1, 2]].view(b_sz, 1, m_pts, 2)

            f_xy = F.grid_sample(triplanes[:, 0], g_xy, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2).transpose(1, 2)
            f_xz = F.grid_sample(triplanes[:, 1], g_xz, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2).transpose(1, 2)
            f_yz = F.grid_sample(triplanes[:, 2], g_yz, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2).transpose(1, 2)

            f_sum = (f_xy + f_xz + f_yz) / 3.0
            f_prod = f_xy * f_xz * f_yz
            raw = self.field_mlp(torch.cat([f_sum, f_prod, coords], dim=-1))  # (B, M, 4)

            # Bounded neural deformation around a smooth base sphere guarantees closed, watertight SDF level-set!
            r_norm = torch.linalg.vector_norm(coords, dim=-1)
            sdf = (r_norm - float(base_radius)) + 0.34 * torch.tanh(raw[..., 0])
            rgb = torch.sigmoid(raw[..., 1:4])
            return sdf, rgb

        def sdf_eikonal_loss(
            self,
            h: torch.Tensor,
            coords: torch.Tensor,
            *,
            target_sdf: torch.Tensor | None = None,
            eikonal_weight: float = 0.1,
            fd_eps: float = 1e-2,
        ) -> torch.Tensor:
            """Differentiable Neuralangelo central-difference Eikonal `(|grad SDF| - 1)^2` + optional SDF L1 loss.

            Uses batched central finite differences along (x, y, z) so gradients flow cleanly through
            `F.grid_sample` bilinear Triplane lookups on both CPU and Blackwell CUDA without requiring
            unsupported double-backward on `grid_sampler_2d_backward`!
            """
            triplanes, _ = self.decode_triplanes(h)
            c = coords.to(device=triplanes.device, dtype=triplanes.dtype)
            b_sz, m_pts, _ = c.shape
            eps = float(fd_eps)
            eye3 = torch.eye(3, device=c.device, dtype=c.dtype) * eps
            # Evaluate center + 6 central-difference offsets in one fused query: (B, 7*M, 3)
            offsets = torch.cat(
                [
                    c,
                    c + eye3[0].view(1, 1, 3),
                    c - eye3[0].view(1, 1, 3),
                    c + eye3[1].view(1, 1, 3),
                    c - eye3[1].view(1, 1, 3),
                    c + eye3[2].view(1, 1, 3),
                    c - eye3[2].view(1, 1, 3),
                ],
                dim=1,
            )
            sdf_all, _ = self.query_triplane(triplanes, offsets)
            sdf_c = sdf_all[:, :m_pts]
            gx = (sdf_all[:, m_pts : 2 * m_pts] - sdf_all[:, 2 * m_pts : 3 * m_pts]) / (2.0 * eps)
            gy = (sdf_all[:, 3 * m_pts : 4 * m_pts] - sdf_all[:, 4 * m_pts : 5 * m_pts]) / (2.0 * eps)
            gz = (sdf_all[:, 5 * m_pts : 6 * m_pts] - sdf_all[:, 6 * m_pts : 7 * m_pts]) / (2.0 * eps)
            grad_norm = torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-8)
            eik = (grad_norm - 1.0).pow(2).mean()
            if target_sdf is not None:
                sup = F.l1_loss(sdf_c, target_sdf.to(device=sdf_c.device, dtype=sdf_c.dtype))
                return sup + float(eikonal_weight) * eik
            return eik

        def decode_splats_tensor(self, cond: torch.Tensor, triplanes: torch.Tensor) -> dict[str, torch.Tensor]:
            """Decode differentiable 3D Gaussian Splat parameter tensors coupled to the neural Triplane."""
            b_sz = int(cond.shape[0])
            q = self.splat_queries.to(device=cond.device, dtype=cond.dtype).expand(b_sz, -1, -1)
            c_exp = cond.unsqueeze(1).expand(-1, self.num_splats, -1)
            raw = self.splat_mlp(torch.cat([c_exp, q], dim=-1))  # (B, K, 14)

            # Anchor splat centers onto/near the learned neural SDF shell!
            pos_raw = torch.tanh(raw[..., 0:3]) * 0.92
            sdf_s, rgb_tri = self.query_triplane(triplanes, pos_raw)
            dir_u = pos_raw / torch.linalg.vector_norm(pos_raw, dim=-1, keepdim=True).clamp_min(1e-5)
            # Pull positions gently toward the zero-isosurface so mesh and splats align spatially!
            positions = (pos_raw - dir_u * (0.45 * sdf_s.unsqueeze(-1))).clamp(-0.98, 0.98)
            normals = positions / torch.linalg.vector_norm(positions, dim=-1, keepdim=True).clamp_min(1e-5)
            scales = 0.015 + 0.08 * torch.sigmoid(raw[..., 3:6])
            rot_raw = raw[..., 6:10]
            rotations = rot_raw / torch.linalg.vector_norm(rot_raw, dim=-1, keepdim=True).clamp_min(1e-6)
            opacities = 0.15 + 0.80 * torch.sigmoid(raw[..., 10])
            colors = 0.5 * torch.sigmoid(raw[..., 11:14]) + 0.5 * rgb_tri
            return {
                "positions": positions,
                "normals": normals,
                "scales": scales,
                "rotations": rotations,
                "opacities": opacities,
                "colors": colors,
            }

        @torch.no_grad()
        def generate_mesh_and_splats(
            self,
            h: torch.Tensor,
            *,
            surface_mode: str = "triplane_sdf",
            iso_grid_res: int | None = None,
            icosphere_subdiv: int | None = None,
            temperature: float = 0.0,
            guidance: float = 1.0,
            seed: int | None = None,
        ) -> tuple[Mesh3D, GaussianSplatCloud, tuple[int, ...]]:
            """Generate a valid manifold `Mesh3D` and aligned `GaussianSplatCloud` from brain latent `h`."""
            triplanes, cond = self.decode_triplanes(h, temperature=temperature, guidance=guidance, seed=seed)
            tri0 = triplanes[:1]
            cond0 = cond[:1]
            dev = tri0.device
            dtype = tri0.dtype

            if surface_mode == "triplane_sdf":
                res = max(8, int(iso_grid_res or self.iso_grid_res))
                lin = torch.linspace(-1.15, 1.15, res, device=dev, dtype=dtype)
                gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
                pts = torch.stack([gx, gy, gz], dim=-1).reshape(1, -1, 3)
                sdf_flat, rgb_flat = self.query_triplane(tri0, pts)
                sdf_np = sdf_flat[0].reshape(res, res, res).detach().cpu().float().numpy()
                rgb_np = rgb_flat[0].reshape(res, res, res, 3).detach().cpu().float().numpy()
                mesh = marching_tetrahedra(sdf_np, bounds=(-1.15, 1.15), iso_level=0.0, color_grid=rgb_np)
                mesh.format_hint = "triplane_sdf"
            elif surface_mode == "displaced_icosphere":
                subdiv = max(1, min(4, int(icosphere_subdiv if icosphere_subdiv is not None else self.icosphere_subdiv)))
                base_v, faces = build_icosphere(subdiv=subdiv)
                pts_t = torch.from_numpy(base_v).to(device=dev, dtype=dtype).unsqueeze(0) * 0.72
                sdf_v, rgb_v = self.query_triplane(tri0, pts_t)
                # Displace strictly radially in [0.42, 1.02] -> guaranteed manifold, zero self-intersection!
                radii = (0.72 - 0.28 * torch.tanh(sdf_v[0])).detach().cpu().float().numpy()[:, None]
                verts = (base_v * radii).astype(np.float32)
                cols = rgb_v[0].detach().cpu().float().numpy().astype(np.float32)
                norms = compute_vertex_normals(verts, faces)
                mesh = Mesh3D(
                    vertices=verts,
                    faces=faces,
                    normals=norms,
                    colors=cols,
                    format_hint="displaced_icosphere",
                    metadata={"subdiv": subdiv},
                )
            else:
                raise ValueError(f"Unsupported surface_mode {surface_mode!r}; expected 'triplane_sdf' or 'displaced_icosphere'")

            sp_t = self.decode_splats_tensor(cond0, tri0)
            splats = GaussianSplatCloud(
                positions=sp_t["positions"][0].detach().cpu().float().numpy(),
                normals=sp_t["normals"][0].detach().cpu().float().numpy(),
                scales=sp_t["scales"][0].detach().cpu().float().numpy(),
                rotations=sp_t["rotations"][0].detach().cpu().float().numpy(),
                opacities=sp_t["opacities"][0].detach().cpu().float().numpy(),
                colors=sp_t["colors"][0].detach().cpu().float().numpy(),
                metadata={"surface_mode": surface_mode},
            )
            return mesh, splats, tuple(int(x) for x in triplanes.shape)

        @torch.no_grad()
        def generate_3d(
            self,
            h: torch.Tensor,
            *,
            name: str = "helix_omni_3d",
            surface_mode: str = "triplane_sdf",
            iso_grid_res: int | None = None,
            icosphere_subdiv: int | None = None,
            temperature: float = 0.0,
            guidance: float = 1.0,
            seed: int | None = None,
            export_formats: tuple[str, ...] = ("glb", "obj", "ply"),
        ) -> dict[str, Any]:
            """Generate mesh + Gaussian splats + geometric audit + ready-to-render `.glb`/`.obj`/`.ply` bytes."""
            mesh, splats, tri_shape = self.generate_mesh_and_splats(
                h,
                surface_mode=surface_mode,
                iso_grid_res=iso_grid_res,
                icosphere_subdiv=icosphere_subdiv,
                temperature=temperature,
                guidance=guidance,
                seed=seed,
            )
            stats = compute_geometry_stats(
                vertices=mesh.vertices,
                faces=mesh.faces,
                normals=mesh.normals,
                colors=mesh.colors,
                splats=splats,
                source_format=surface_mode,
            )
            exports: dict[str, bytes] = {}
            fmts = {str(f).lower().lstrip(".") for f in export_formats}
            if "glb" in fmts:
                exports["glb"] = export_mesh_glb(mesh, name=name)
            if "obj" in fmts:
                exports["obj"] = export_mesh_obj(mesh, name=name)
            if "stl" in fmts:
                exports["stl"] = export_mesh_stl(mesh, binary=True, name=name)
            if "ply" in fmts:
                exports["ply"] = export_splat_ply(splats, binary=True)
            return {
                "mesh": mesh,
                "splats": splats,
                "stats": stats,
                "triplane_shape": list(tri_shape),
                "exports": exports,
            }

    class Omni3DCortex(nn.Module):
        """Unified 6th Modality Lobe (`Omni3DCortex`) for ONE Linked HELIX Omni Brain (`enable_3d_cortex`)."""

        def __init__(self, config: Omni3DCortexConfig | None = None) -> None:
            super().__init__()
            self.config = config or Omni3DCortexConfig()
            self.enable_3d_cortex = bool(self.config.enable_3d_cortex)
            self.encoder = Omni3DPointMeshEncoder(
                d_model=self.config.d_model,
                hidden_dim=self.config.encoder_hidden,
                num_tokens=self.config.num_tokens,
                fourier_bands=self.config.fourier_bands,
            )
            self.generator = Omni3DTriplaneGenerator(
                d_model=self.config.d_model,
                cond_dim=self.config.cond_dim,
                triplane_res=self.config.triplane_res,
                triplane_channels=self.config.triplane_channels,
                sdf_hidden=self.config.sdf_hidden,
                num_splats=self.config.num_splats,
                iso_grid_res=self.config.iso_grid_res,
                icosphere_subdiv=self.config.icosphere_subdiv,
            )

        def encode_3d_bytes(
            self,
            raw: bytes,
            *,
            filename: str = "",
            format_hint: str = "",
            seed: int = 2026,
        ) -> tuple[torch.Tensor, Parsed3DAsset]:
            """Parse any supported 3D file bytes and project into `(1, T_3d, d_model)` cortical tokens."""
            asset = parse_3d_bytes(
                raw,
                filename=filename,
                format_hint=format_hint,
                num_sample_points=self.config.num_sample_points,
                seed=seed,
            )
            tokens, _ = self.encoder.encode_asset(asset)
            return tokens, asset

        def generate_from_hidden(
            self,
            hidden: torch.Tensor,
            *,
            name: str = "helix_omni_3d",
            surface_mode: str | None = None,
            temperature: float = 0.0,
            guidance: float = 1.0,
            seed: int | None = None,
            export_formats: tuple[str, ...] = ("glb", "obj", "ply"),
        ) -> dict[str, Any]:
            """Generate renderable 3D mesh + Gaussian splats directly from the ONE Omni Brain hidden state."""
            return self.generator.generate_3d(
                hidden,
                name=name,
                surface_mode=surface_mode or self.config.default_surface_mode,
                temperature=temperature,
                guidance=guidance,
                seed=seed,
                export_formats=export_formats,
            )

        def parameter_budget(self) -> dict[str, Any]:
            """Exact runtime parameter & compressed E8 byte count for this Omni3DCortex instance."""
            enc_p = sum(p.numel() for p in self.encoder.parameters())
            gen_p = sum(p.numel() for p in self.generator.parameters())
            tot_p = enc_p + gen_p
            bf16_mb = (tot_p * 2.0) / (1024.0 * 1024.0)
            e8_2bit_mb = (tot_p * 2.1 / 8.0) / (1024.0 * 1024.0)
            e8_1bit_mb = (tot_p * 1.05 / 8.0) / (1024.0 * 1024.0)
            return {
                "version": VERSION,
                "enable_3d_cortex": self.enable_3d_cortex,
                "d_model": self.config.d_model,
                "encoder_params": int(enc_p),
                "generator_params": int(gen_p),
                "total_params": int(tot_p),
                "bf16_mb": round(bf16_mb, 3),
                "e8_2bit_mb": round(e8_2bit_mb, 3),
                "e8_1bit_mb": round(e8_1bit_mb, 3),
                "fits_20mb_e8_budget": bool(e8_2bit_mb < 20.0),
            }

    Omni3DPointMeshEncoder.__module__ = __name__
    Omni3DPointMeshEncoder.__qualname__ = "Omni3DPointMeshEncoder"
    Omni3DTriplaneGenerator.__module__ = __name__
    Omni3DTriplaneGenerator.__qualname__ = "Omni3DTriplaneGenerator"
    Omni3DCortex.__module__ = __name__
    Omni3DCortex.__qualname__ = "Omni3DCortex"

    _TORCH_3D_MODULES = {
        "Omni3DPointMeshEncoder": Omni3DPointMeshEncoder,
        "Omni3DTriplaneGenerator": Omni3DTriplaneGenerator,
        "Omni3DCortex": Omni3DCortex,
    }
    globals().update(_TORCH_3D_MODULES)
    return _TORCH_3D_MODULES


def __getattr__(name: str) -> Any:
    if name in ("Omni3DPointMeshEncoder", "Omni3DTriplaneGenerator", "Omni3DCortex"):
        return _load_torch_3d_modules()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "GaussianSplatCloud",
    "Geometry3DStats",
    "MAX_3D_BYTES",
    "MAX_3D_FACES",
    "MAX_3D_VERTICES",
    "Mesh3D",
    "Omni3DCortex",
    "Omni3DCortexConfig",
    "Omni3DPointMeshEncoder",
    "Omni3DTriplaneGenerator",
    "Parsed3DAsset",
    "SUPPORTED_3D_FORMATS",
    "VERSION",
    "build_icosphere",
    "compute_geometry_stats",
    "compute_vertex_normals",
    "detect_3d_format",
    "export_mesh_glb",
    "export_mesh_obj",
    "export_mesh_stl",
    "export_splat_ply",
    "marching_tetrahedra",
    "normalize_and_sample_points",
    "parse_3d_bytes",
    "parse_3d_file",
    "parse_glb_bytes",
    "parse_obj_bytes",
    "parse_ply_bytes",
    "parse_stl_bytes",
    "weld_vertices",
]
