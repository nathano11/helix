"""Wave 5 Sprint 5D tests: Native 6th Modality `Omni3DCortex` (3D Intake + Triplane SDF/Splat Generation).

Runs strictly on CPU (hands off Windows RTX 5090 & DGX Spark GPU!) while proving:
  1. Strict zero top-level `torch` import via isolated subprocess + strict LF contract.
  2. Exact Kuhn 6-tetrahedron Marching Tetrahedra watertightness, manifoldness, positive volume,
     and topology (sphere Euler=2, genus-1 torus Euler=0).
  3. Full round-trip parsing & exporting across `.obj` (quads + negative indices + RGB),
     `.stl` (binary with `solid` header trap + ASCII + vertex welding), `.ply` (ASCII/LE/BE mesh
     & 3D Gaussian Splat), and glTF 2.0 `.glb` (magic, PBR material, node TRS, byteStride).
  4. End-to-end `Omni3DCortex`: parse -> `Omni3DPointMeshEncoder` -> `Omni3DTriplaneGenerator`
     (`triplane_sdf` & `displaced_icosphere` + 3D Gaussian Splats) -> export `.glb`/`.obj`/`.ply`
     -> re-parse & re-encode validation, plus `< 20 MB` E8 budget even at Qwen4 `d_model=4096`.
  5. Differentiable Eikonal + supervised SDF + Gaussian Splat gradient flow for joint Omni training.
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from qwen_learning.omni_3d_cortex import (
    GaussianSplatCloud,
    Mesh3D,
    Omni3DCortexConfig,
    build_icosphere,
    compute_geometry_stats,
    compute_vertex_normals,
    export_mesh_glb,
    export_mesh_obj,
    export_mesh_stl,
    export_splat_ply,
    marching_tetrahedra,
    parse_3d_bytes,
    parse_3d_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_colored_icosphere(subdiv: int = 2, radius: float = 1.0) -> Mesh3D:
    verts, faces = build_icosphere(subdiv=subdiv)
    verts = (verts * float(radius)).astype(np.float32)
    norms = compute_vertex_normals(verts, faces)
    cols = np.clip(0.5 * (norms + 1.0), 0.0, 1.0).astype(np.float32)
    return Mesh3D(vertices=verts, faces=faces, normals=norms, colors=cols, format_hint="icosphere")


def test_1_zero_top_level_torch_import_subprocess_and_lf_contract() -> None:
    # 1. Isolated subprocess proves importing & using ALL parsers, geometry & exporters imports ZERO torch!
    code = (
        "import sys; "
        "import qwen_learning.omni_3d_cortex as c3d; "
        "assert 'torch' not in sys.modules, 'torch leaked at import'; "
        "v, f = c3d.build_icosphere(1); "
        "m = c3d.Mesh3D(v, f, c3d.compute_vertex_normals(v, f)); "
        "glb = c3d.export_mesh_glb(m); "
        "obj = c3d.export_mesh_obj(m); "
        "stl = c3d.export_mesh_stl(m, binary=True); "
        "a1 = c3d.parse_3d_bytes(glb); "
        "a2 = c3d.parse_3d_bytes(obj); "
        "a3 = c3d.parse_3d_bytes(stl); "
        "assert a1.stats.is_watertight and a2.stats.is_watertight and a3.stats.is_watertight; "
        "b = c3d.Omni3DCortexConfig(d_model=4096).estimate_budget(); "
        "assert b['fits_20mb_e8_budget']; "
        "assert 'torch' not in sys.modules, 'torch leaked during pure-numpy 3D intake/export'; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ZERO_TORCH_OK" in proc.stdout

    # 2. Strict LF line endings on both Sprint 5D files
    for rel in ("qwen_learning/omni_3d_cortex.py", "tests/test_omni_3d_cortex.py"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"


def test_2_marching_tetrahedra_watertight_sphere_and_genus1_torus() -> None:
    res = 20
    lin = np.linspace(-1.15, 1.15, res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")

    # 1. Sphere SDF (r=0.75): closed, watertight, manifold, Euler chi == 2, accurate area & volume!
    r_sph = 0.75
    sdf_sph = np.sqrt(gx * gx + gy * gy + gz * gz) - r_sph
    rgb_sph = np.clip(0.5 + 0.4 * np.stack([gx, gy, gz], axis=-1), 0.0, 1.0)
    mesh_sph = marching_tetrahedra(sdf_sph, bounds=(-1.15, 1.15), iso_level=0.0, color_grid=rgb_sph)
    st_sph = compute_geometry_stats(
        vertices=mesh_sph.vertices,
        faces=mesh_sph.faces,
        normals=mesh_sph.normals,
        colors=mesh_sph.colors,
        source_format="marching_tetrahedra",
    )
    assert st_sph.is_manifold_edges is True, st_sph
    assert st_sph.is_watertight is True, st_sph
    assert st_sph.boundary_edge_count == 0
    assert st_sph.non_manifold_edge_count == 0
    assert st_sph.degenerate_face_count == 0
    assert st_sph.euler_characteristic == 2
    exact_vol = (4.0 / 3.0) * math.pi * (r_sph ** 3)
    exact_area = 4.0 * math.pi * (r_sph ** 2)
    assert st_sph.signed_volume > 0.0
    assert abs(st_sph.signed_volume - exact_vol) / exact_vol < 0.08
    assert abs(st_sph.surface_area - exact_area) / exact_area < 0.08

    # 2. Genus-1 Torus SDF (R=0.65, r=0.25): watertight manifold with EXACT Euler characteristic == 0!
    r_maj, r_min = 0.65, 0.25
    q_rad = np.sqrt(gx * gx + gy * gy) - r_maj
    sdf_tor = np.sqrt(q_rad * q_rad + gz * gz) - r_min
    mesh_tor = marching_tetrahedra(sdf_tor, bounds=(-1.15, 1.15), iso_level=0.0)
    st_tor = compute_geometry_stats(
        vertices=mesh_tor.vertices,
        faces=mesh_tor.faces,
        normals=mesh_tor.normals,
        source_format="marching_tetrahedra",
    )
    assert st_tor.is_manifold_edges is True, st_tor
    assert st_tor.is_watertight is True, st_tor
    assert st_tor.boundary_edge_count == 0
    assert st_tor.non_manifold_edge_count == 0
    assert st_tor.degenerate_face_count == 0
    assert st_tor.euler_characteristic == 0
    assert st_tor.signed_volume > 0.0


def test_3_all_four_parsers_roundtrip_obj_stl_ply_glb_and_geometry_stats(tmp_path: Path) -> None:
    ico = _make_colored_icosphere(subdiv=2, radius=1.5)
    base_stats = compute_geometry_stats(
        vertices=ico.vertices, faces=ico.faces, normals=ico.normals, colors=ico.colors
    )
    assert base_stats.vertex_count == 162
    assert base_stats.face_count == 320
    assert base_stats.is_watertight is True
    assert base_stats.euler_characteristic == 2

    # --- A. Wavefront .obj round-trip + quad/negative-index parsing ---
    obj_bytes = export_mesh_obj(ico, name="ico_test")
    obj_path = tmp_path / "ico.obj"
    obj_path.write_bytes(obj_bytes)
    a_obj = parse_3d_file(obj_path, num_sample_points=256)
    assert a_obj.stats.source_format == "obj"
    assert a_obj.stats.vertex_count == 162
    assert a_obj.stats.face_count == 320
    assert a_obj.stats.is_watertight is True
    assert a_obj.stats.has_colors is True
    assert a_obj.points_normals.shape == (256, 6)
    assert bool(np.isfinite(a_obj.points_normals).all())
    assert float(np.linalg.norm(a_obj.points_normals[:, :3], axis=-1).max()) <= 1.001
    assert abs(float(np.linalg.norm(a_obj.points_normals[:, 3:], axis=-1).mean()) - 1.0) < 1e-3

    # Quad cube with negative relative OBJ indices -> fan-triangulated into 12 watertight triangles!
    obj_quad_cube = (
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "v 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
        "f -8 -5 -6 -7\n"
        "f 5 6 7 8\n"
        "f 1 2 6 5\n"
        "f 2 3 7 6\n"
        "f 3 4 8 7\n"
        "f 4 1 5 8\n"
    ).encode("ascii")
    a_cube = parse_3d_bytes(obj_quad_cube, filename="cube.obj", num_sample_points=128)
    assert a_cube.stats.vertex_count == 8
    assert a_cube.stats.face_count == 12
    assert a_cube.stats.is_watertight is True
    assert a_cube.stats.euler_characteristic == 2
    assert abs(a_cube.stats.abs_volume - 1.0) < 1e-4
    assert abs(a_cube.stats.surface_area - 6.0) < 1e-4

    # --- B. Binary & ASCII .stl round-trip (including binary header starting with 'solid'!) ---
    stl_bin = export_mesh_stl(ico, binary=True, name="ico_bin")
    stl_bin_solid_trap = b"solid tricky_binary_hdr".ljust(80, b" ") + stl_bin[80:]
    stl_asc = export_mesh_stl(ico, binary=False, name="ico_asc")
    for raw_stl, enc in ((stl_bin, "binary"), (stl_bin_solid_trap, "binary"), (stl_asc, "ascii")):
        a_stl = parse_3d_bytes(raw_stl, num_sample_points=256)
        assert a_stl.stats.source_format == "stl"
        assert a_stl.mesh is not None and a_stl.mesh.metadata["stl_encoding"] == enc
        assert a_stl.stats.vertex_count == 162
        assert a_stl.stats.face_count == 320
        assert a_stl.stats.is_watertight is True
        assert a_stl.stats.euler_characteristic == 2
        assert abs(a_stl.stats.signed_volume - base_stats.signed_volume) < 1e-3

    # --- C. Binary & ASCII .ply (3D Gaussian Splatting + mesh PLY) ---
    rng = np.random.default_rng(551)
    k_sp = 64
    pos = rng.normal(size=(k_sp, 3)).astype(np.float32) * 0.5
    nrm = pos / np.maximum(np.linalg.norm(pos, axis=-1, keepdims=True), 1e-6)
    scl = rng.uniform(0.02, 0.12, size=(k_sp, 3)).astype(np.float32)
    rot = rng.normal(size=(k_sp, 4)).astype(np.float32)
    rot = rot / np.linalg.norm(rot, axis=-1, keepdims=True)
    opa = rng.uniform(0.2, 0.95, size=(k_sp,)).astype(np.float32)
    col = rng.uniform(0.05, 0.95, size=(k_sp, 3)).astype(np.float32)
    splats_in = GaussianSplatCloud(positions=pos, normals=nrm, scales=scl, rotations=rot, opacities=opa, colors=col)

    for is_bin in (True, False):
        ply_raw = export_splat_ply(splats_in, binary=is_bin)
        a_ply = parse_3d_bytes(ply_raw, num_sample_points=128)
        assert a_ply.stats.source_format == "ply"
        assert a_ply.stats.has_gaussian_splats is True
        assert a_ply.splats is not None
        assert a_ply.splats.positions.shape == (k_sp, 3)
        assert float(np.abs(a_ply.splats.positions - pos).max()) < 1e-4
        assert float(np.abs(a_ply.splats.scales - scl).max()) < 1e-4
        assert float(np.abs(a_ply.splats.rotations - rot).max()) < 1e-4
        assert float(np.abs(a_ply.splats.opacities - opa).max()) < 1e-4
        assert float(np.abs(a_ply.splats.colors - col).max()) < 1e-3

    # Also verify ASCII mesh PLY with faces + uchar RGB
    ply_mesh_ascii = (
        "ply\nformat ascii 1.0\n"
        "element vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "element face 4\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n0 0 1 255 255 0\n"
        "3 0 2 1\n3 0 1 3\n3 1 2 3\n3 2 0 3\n"
    ).encode("ascii")
    a_pm = parse_3d_bytes(ply_mesh_ascii, num_sample_points=64)
    assert a_pm.stats.vertex_count == 4 and a_pm.stats.face_count == 4
    assert a_pm.stats.is_watertight is True and a_pm.stats.has_colors is True

    # --- D. glTF 2.0 .glb export -> header/JSON/PBR validation -> re-parse + node TRS + byteStride ---
    glb_raw = export_mesh_glb(ico, name="ico_glb")
    assert glb_raw[:4] == b"glTF"
    magic, ver, total_len = struct.unpack_from("<4sII", glb_raw, 0)
    assert magic == b"glTF" and ver == 2 and total_len == len(glb_raw)
    j_len, j_type = struct.unpack_from("<II", glb_raw, 12)
    assert j_type == 0x4E4F534A
    gltf_doc = json.loads(glb_raw[20 : 20 + j_len].decode("utf-8"))
    assert gltf_doc["asset"]["version"] == "2.0"
    assert "pbrMetallicRoughness" in gltf_doc["materials"][0]
    assert "min" in gltf_doc["accessors"][0] and "max" in gltf_doc["accessors"][0]

    a_glb = parse_3d_bytes(glb_raw, num_sample_points=256)
    assert a_glb.stats.source_format == "glb"
    assert a_glb.stats.vertex_count == 162
    assert a_glb.stats.face_count == 320
    assert a_glb.stats.is_watertight is True
    assert a_glb.stats.euler_characteristic == 2
    assert a_glb.stats.has_colors is True
    assert a_glb.mesh is not None
    assert float(np.abs(a_glb.mesh.vertices - ico.vertices).max()) < 1e-5

    # Synthetic GLB with node translation+scale AND interleaved byteStride=24 (pos+normal interleaved!)
    interleaved = np.concatenate([ico.vertices, ico.normals], axis=-1).astype("<f4").tobytes()
    idx_u16 = ico.faces.astype("<u2").tobytes()
    bin_s = bytearray(interleaved)
    idx_off = len(bin_s)
    bin_s.extend(idx_u16)
    while len(bin_s) % 4:
        bin_s.append(0)
    doc_s = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "translation": [2.0, 0.0, 0.0], "scale": [2.0, 2.0, 2.0]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "mode": 4}]}],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 162, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 162, "type": "VEC3"},
            {"bufferView": 1, "byteOffset": 0, "componentType": 5123, "count": 960, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(interleaved), "byteStride": 24},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_u16)},
        ],
        "buffers": [{"byteLength": len(bin_s)}],
    }
    js_s = json.dumps(doc_s, separators=(",", ":")).encode("utf-8")
    js_s += b" " * ((4 - len(js_s) % 4) % 4)
    glb_s = (
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js_s) + 8 + len(bin_s))
        + struct.pack("<II", len(js_s), 0x4E4F534A)
        + js_s
        + struct.pack("<II", len(bin_s), 0x004E4942)
        + bytes(bin_s)
    )
    a_glb_s = parse_3d_bytes(glb_s, num_sample_points=128)
    assert abs(a_glb_s.stats.centroid[0] - 2.0) < 1e-4
    assert abs(a_glb_s.stats.bounding_radius - 3.0) < 1e-3

    # --- E. Malformed / NaN input rejection ---
    with pytest.raises(ValueError):
        parse_3d_bytes(b"")
    with pytest.raises(ValueError, match="GLB"):
        parse_3d_bytes(b"glTF" + struct.pack("<II", 99, 20) + b"\x00" * 8)
    with pytest.raises(ValueError, match="NaN"):
        parse_3d_bytes(b"v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", filename="bad.obj")


def test_4_omni_3d_cortex_full_pipeline_encode_generate_export_reparse_and_budget() -> None:
    import torch
    from qwen_learning.omni_3d_cortex import Omni3DCortex, Omni3DPointMeshEncoder, Omni3DTriplaneGenerator

    torch.manual_seed(554)

    # 1. Verify FULL Qwen4 d_model=4096 Omni3DCortex stays strictly < 20 MB in E8 (and compact in BF16!)
    cfg_4k = Omni3DCortexConfig(enable_3d_cortex=True, d_model=4096)
    cortex_4k = Omni3DCortex(cfg_4k)
    bud_4k = cortex_4k.parameter_budget()
    assert bud_4k["enable_3d_cortex"] is True
    assert bud_4k["e8_2bit_mb"] < 20.0, bud_4k
    assert bud_4k["bf16_mb"] < 20.0, bud_4k
    assert bud_4k["fits_20mb_e8_budget"] is True
    del cortex_4k

    # 2. Build compact CPU-testable Omni3DCortex and run FULL parse -> encode -> generate -> export -> re-parse!
    cfg = Omni3DCortexConfig(
        enable_3d_cortex=True,
        d_model=128,
        encoder_hidden=96,
        num_tokens=16,
        num_sample_points=256,
        cond_dim=96,
        triplane_res=24,
        triplane_channels=16,
        sdf_hidden=48,
        iso_grid_res=14,
        icosphere_subdiv=2,
        num_splats=96,
    )
    cortex = Omni3DCortex(cfg)
    cortex.eval()
    assert isinstance(cortex.encoder, Omni3DPointMeshEncoder)
    assert isinstance(cortex.generator, Omni3DTriplaneGenerator)

    # Encode two distinct 3D inputs (sphere vs stretched ellipsoid) and verify distinct cortical tokens
    sph_glb = export_mesh_glb(_make_colored_icosphere(subdiv=2, radius=1.0), name="sphere")
    ico_v, ico_f = build_icosphere(subdiv=2)
    ellip_v = ico_v * np.array([[1.8, 0.5, 0.5]], dtype=np.float32)
    ellip_glb = export_mesh_glb(Mesh3D(ellip_v, ico_f, compute_vertex_normals(ellip_v, ico_f)), name="ellip")

    tok_sph, asset_sph = cortex.encode_3d_bytes(sph_glb, filename="sphere.glb")
    tok_ell, _ = cortex.encode_3d_bytes(ellip_glb, filename="ellip.glb")
    assert tok_sph.shape == (1, 16, 128)
    assert bool(torch.isfinite(tok_sph).all().item())
    assert asset_sph.stats.is_watertight is True
    assert float((tok_sph - tok_ell).abs().mean().item()) > 1e-3

    # Generate valid renderable 3D models in BOTH surface modes directly from the encoded cortical tokens!
    for mode in ("triplane_sdf", "displaced_icosphere"):
        gen = cortex.generate_from_hidden(
            tok_sph,
            name=f"gen_{mode}",
            surface_mode=mode,
            temperature=0.25,
            guidance=1.2,
            seed=2026,
            export_formats=("glb", "obj", "stl", "ply"),
        )
        assert gen["triplane_shape"] == [1, 3, 16, 24, 24]
        assert gen["stats"].is_manifold_edges is True, (mode, gen["stats"])
        assert gen["stats"].is_watertight is True, (mode, gen["stats"])
        assert gen["stats"].degenerate_face_count == 0
        assert gen["stats"].signed_volume > 0.0

        # Re-parse exported .glb -> valid magic, watertight manifold, zero NaN/Inf, re-encodable!
        glb_out = gen["exports"]["glb"]
        assert glb_out[:4] == b"glTF"
        rep_glb = parse_3d_bytes(glb_out, num_sample_points=256)
        assert rep_glb.stats.is_manifold_edges is True
        assert rep_glb.stats.is_watertight is True
        assert rep_glb.stats.degenerate_face_count == 0
        assert rep_glb.stats.face_count == gen["stats"].face_count
        assert bool(np.isfinite(rep_glb.points_normals).all())

        # Re-parse exported .obj & .stl -> watertight manifold!
        rep_obj = parse_3d_bytes(gen["exports"]["obj"], filename="out.obj", num_sample_points=128)
        assert rep_obj.stats.is_watertight is True
        assert rep_obj.stats.face_count == gen["stats"].face_count
        rep_stl = parse_3d_bytes(gen["exports"]["stl"], num_sample_points=128)
        assert rep_stl.stats.is_watertight is True
        assert rep_stl.stats.face_count == gen["stats"].face_count

        # Re-parse exported Gaussian Splat .ply -> exact splat count, positive scales, unit quats, valid opacity/RGB!
        rep_ply = parse_3d_bytes(gen["exports"]["ply"], num_sample_points=96)
        assert rep_ply.stats.has_gaussian_splats is True
        assert rep_ply.splats is not None
        assert rep_ply.splats.positions.shape == (96, 3)
        assert bool((rep_ply.splats.scales > 0.0).all())
        q_norms = np.linalg.norm(rep_ply.splats.rotations, axis=-1)
        assert float(np.abs(q_norms - 1.0).max()) < 1e-4
        assert bool(((rep_ply.splats.opacities > 0.0) & (rep_ply.splats.opacities < 1.0)).all())
        assert bool(((rep_ply.splats.colors >= 0.0) & (rep_ply.splats.colors <= 1.0)).all())

        # Re-encode generated .glb back through Omni3DPointMeshEncoder (closed cognitive 3D loop!)
        tok_rt, _ = cortex.encode_3d_bytes(glb_out, filename="generated.glb")
        assert tok_rt.shape == (1, 16, 128)
        assert bool(torch.isfinite(tok_rt).all().item())


def test_5_differentiable_triplane_sdf_eikonal_and_splat_training_step() -> None:
    import torch
    from qwen_learning.omni_3d_cortex import Omni3DCortex

    torch.manual_seed(555)
    cfg = Omni3DCortexConfig(
        d_model=64,
        encoder_hidden=64,
        num_tokens=8,
        cond_dim=64,
        triplane_res=16,
        triplane_channels=12,
        sdf_hidden=32,
        num_splats=32,
    )
    cortex = Omni3DCortex(cfg)
    cortex.train()

    # Synthetic normalized input point cloud -> cortical tokens -> Triplane SDF Eikonal + Splat loss
    pts_in = torch.randn((2, 64, 6), dtype=torch.float32)
    pts_in[..., :3] = pts_in[..., :3] / pts_in[..., :3].norm(dim=-1, keepdim=True).clamp_min(1e-5) * 0.7
    pts_in[..., 3:] = pts_in[..., 3:] / pts_in[..., 3:].norm(dim=-1, keepdim=True).clamp_min(1e-5)

    tokens = cortex.encoder(pts_in)  # (2, 8, 64)
    coords = torch.empty((2, 48, 3), dtype=torch.float32).uniform_(-1.0, 1.0)
    target_sdf = coords.norm(dim=-1) - 0.72

    loss_sdf = cortex.generator.sdf_eikonal_loss(tokens, coords, target_sdf=target_sdf, eikonal_weight=0.1)
    tri, cond = cortex.generator.decode_triplanes(tokens)
    sp = cortex.generator.decode_splats_tensor(cond, tri)
    loss_splat = (sp["positions"].norm(dim=-1) - 0.72).pow(2).mean()
    total_loss = loss_sdf + 0.25 * loss_splat

    assert bool(torch.isfinite(total_loss).item())
    total_loss.backward()

    enc_grad = sum(float(p.grad.abs().sum().item()) for p in cortex.encoder.parameters() if p.grad is not None)
    gen_grad = sum(float(p.grad.abs().sum().item()) for p in cortex.generator.parameters() if p.grad is not None)
    assert enc_grad > 0.0 and math.isfinite(enc_grad)
    assert gen_grad > 0.0 and math.isfinite(gen_grad)
