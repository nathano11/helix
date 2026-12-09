"""Wave 6 Lane 5 end-to-end integration tests for Native 6th Modality (Omni3DCortex):
1. Zero-top-level-torch `.obj`/`.stl`/`.ply`/`.glb` intake in `omni_media_ingest.py` & `POST /api/omni/ingest`
2. Step-0-zero `self.cortex_3d` wiring + `strict=False` legacy checkpoint compat in `unified_omni_model.py`
3. First-class `harness_generate_3d` tool + untruncated `tool_result.media` `.glb`/`.obj` side-channel in `chat_tools.py`
4. UI interactive 3D preview (`parseGlbForPreview`, `parseObjForPreview`, `/3d`, `generate_3d`)
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from qwen_learning import chat_tools, harness_tools, omni_3d_cortex, omni_media_ingest
from qwen_learning.service import ServiceApp
from qwen_learning.users import create_user
from qwen_learning.workflow import Workflow

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_mesh_bytes() -> dict[str, bytes]:
    verts, faces = omni_3d_cortex.build_icosphere(subdiv=1)
    norms = omni_3d_cortex.compute_vertex_normals(verts, faces)
    cols = np.clip((verts + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    mesh = omni_3d_cortex.Mesh3D(vertices=verts, faces=faces, normals=norms, colors=cols)
    splats = omni_3d_cortex.GaussianSplatCloud(
        positions=verts.astype(np.float32),
        normals=norms.astype(np.float32),
        scales=np.full_like(verts, 0.05, dtype=np.float32),
        rotations=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (verts.shape[0], 1)),
        opacities=np.full((verts.shape[0],), 0.85, dtype=np.float32),
        colors=cols,
    )
    return {
        "glb": omni_3d_cortex.export_mesh_glb(mesh, name="ico"),
        "obj": omni_3d_cortex.export_mesh_obj(mesh, name="ico"),
        "stl": omni_3d_cortex.export_mesh_stl(mesh, binary=True, name="ico"),
        "ply": omni_3d_cortex.export_splat_ply(splats, binary=True),
    }


def test_zero_torch_3d_ingest_all_four_formats_and_service_endpoint() -> None:
    samples = _make_sample_mesh_bytes()

    # Subprocess proof: importing omni_media_ingest and ingesting .glb/.obj/.stl/.ply NEVER imports torch!
    code = """
import sys
import numpy as np
from qwen_learning import omni_3d_cortex, omni_media_ingest
verts, faces = omni_3d_cortex.build_icosphere(subdiv=1)
norms = omni_3d_cortex.compute_vertex_normals(verts, faces)
mesh = omni_3d_cortex.Mesh3D(vertices=verts, faces=faces, normals=norms)
glb = omni_3d_cortex.export_mesh_glb(mesh, name="probe")
res = omni_media_ingest.ingest_media_bytes(glb, filename="probe.glb")
assert res["ok"] is True and res["kind"] == "model_3d"
assert res["model_3d"]["stats"]["is_watertight"] is True
assert "torch" not in sys.modules, "omni_media_ingest 3D path must remain 100% zero-torch!"
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr

    for ext, raw in samples.items():
        res = omni_media_ingest.ingest_media_bytes(raw, filename=f"shape.{ext}")
        assert res["ok"] is True
        assert res["kind"] == "model_3d"
        assert res["model_3d"] is not None
        st = res["model_3d"]["stats"]
        assert st["vertex_count"] > 0
        assert "[HELIX-MEDIA-INGEST kind=model_3d" in res["summary"]
        assert "3D Asset" in res["summary"]
        if ext != "ply":
            assert st["face_count"] == 80
            assert st["is_watertight"] is True
        else:
            assert st["has_gaussian_splats"] is True
        # Isometric preview PNG generated without torch and validated cleanly for chat vision context
        assert res["chat_images"] and res["chat_images"][0].startswith("data:image/png;base64,")
        summary_text, img_parts = omni_media_ingest.validate_chat_media_items([res])
        assert "3D Asset" in summary_text
        assert len(img_parts) == 1

    # End-to-end POST /api/omni/ingest through ServiceApp with kind="model_3d" and kind="3d"
    with tempfile.TemporaryDirectory() as td:
        create_user("member1", "password-1234", "member", state_dir=td)
        model = Mock(model="test-model", base_url="http://127.0.0.1:8091")
        app = ServiceApp(Workflow(td, client=model), token="tok-3d")
        login_status, _, login_raw = app.handle(
            "POST",
            "/api/user/login",
            {"Host": "127.0.0.1:8092", "X-Qwen-Token": "tok-3d", "Content-Type": "application/json"},
            json.dumps({"name": "member1", "password": "password-1234"}).encode("utf-8"),
        )
        assert login_status == 200
        sess = json.loads(login_raw)
        hdrs = {
            "Host": "127.0.0.1:8092",
            "X-Qwen-Token": "tok-3d",
            "X-Qwen-User": sess["user"],
            "X-Qwen-Session": sess["token"],
            "Content-Type": "application/json",
        }
        b64_glb = base64.b64encode(samples["glb"]).decode("ascii")
        for req_kind in ("model_3d", "3d", "auto"):
            status, _ctype, body = app.handle(
                "POST",
                "/api/omni/ingest",
                hdrs,
                json.dumps({"filename": "mesh.glb", "kind": req_kind, "data_base64": b64_glb}).encode("utf-8"),
            )
            assert status == 200, body.decode("utf-8", errors="replace")
            data = json.loads(body)
            assert data["ok"] is True and data["kind"] == "model_3d"
            assert data["model_3d"]["stats"]["is_watertight"] is True


def test_unified_omni_model_cortex_3d_step0_zero_drift_legacy_compat_and_generate_media() -> None:
    import torch
    from safetensors.torch import load_file, save_file
    from qwen_learning.omni_harness import _CorticalServingBackbone
    from qwen_learning.unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig

    torch.manual_seed(1337)
    bb = _CorticalServingBackbone(d_model=128, vocab_size=256)
    cfg = UnifiedOmniConfig(
        backbone_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
        d_model=128,
        image_size=32,
        patch_size=16,
        video_default_frames=4,
        audio_out_frames=16,
        music_out_frames=24,
        spatial_num_points=16,
        enable_3d_cortex=True,
        cortex_3d_tokens=8,
        cortex_3d_triplane_res=16,
        cortex_3d_num_splats=64,
    )
    model = UnifiedOmniBrainModel(bb, cfg)
    model.eval()
    assert hasattr(model, "cortex_3d") and hasattr(model, "cortex_3d_gate")
    assert float(model.cortex_3d_gate.item()) == 0.0

    ids = torch.tensor([[3, 9, 17, 25]], dtype=torch.long)
    with torch.no_grad():
        base_out = model.forward_omni(input_ids=ids, decode_modalities=False)
        gated_out = model.forward_omni(input_ids=ids, decode_modalities=False, apply_3d_cortex=True)

    # Step-0 exact 0.000000 output drift when cortex_3d_gate == 0.0
    assert torch.allclose(base_out["pooled_hidden"], gated_out["pooled_hidden"], atol=0.0, rtol=0.0)
    assert "cortex_3d" in gated_out
    assert tuple(gated_out["cortex_3d"]["triplanes"].shape)[:2] == (1, 3)

    # 3D mesh point-cloud intake through shared token stream + gradients flow cleanly into cortex_3d.encoder
    model.train()
    verts, faces = omni_3d_cortex.build_icosphere(subdiv=1)
    norms = omni_3d_cortex.compute_vertex_normals(verts, faces)
    pts6_np, _ = omni_3d_cortex.normalize_and_sample_points(vertices=verts, normals=norms, faces=faces, num_points=64)
    pts6_t = torch.from_numpy(pts6_np).unsqueeze(0)
    out_3d_in = model.forward_omni(input_ids=ids, mesh_3d_points=pts6_t, decode_modalities=False)
    assert "cortex_3d" in out_3d_in["modality_spans"]
    assert "cortex_3d" in out_3d_in
    loss = out_3d_in["pooled_hidden"].pow(2).mean() + out_3d_in["cortex_3d"]["triplanes"].pow(2).mean()
    loss.backward()
    assert model.cortex_3d.encoder.out_proj.weight.grad is not None
    assert float(model.cortex_3d.encoder.out_proj.weight.grad.abs().sum().item()) > 0.0

    # End-to-end generate_media(modalities=("spatial_3d", "3d")) produces BOTH spatial_3d (compat) AND model_3d (.glb/.obj/.ply)
    model.eval()
    media = model.generate_media(input_ids=ids, modalities=("spatial_3d", "3d"))
    assert media["ok"] is True
    arts = media["artifacts"]
    assert "spatial_3d" in arts and arts["spatial_3d"]["num_points"] == 16
    assert "model_3d" in arts
    m3d = arts["model_3d"]
    assert m3d["kind"] == "model_3d" and m3d["mime_type"] == "model/gltf-binary"
    glb_raw = base64.b64decode(m3d["data_uri"].split(",", 1)[1])
    obj_raw = base64.b64decode(m3d["obj_data_uri"].split(",", 1)[1])
    ply_raw = base64.b64decode(m3d["ply_data_uri"].split(",", 1)[1])
    assert glb_raw[:4] == b"glTF"
    assert b"v " in obj_raw and b"f " in obj_raw
    assert ply_raw.startswith(b"ply\n")
    assert m3d["stats"]["is_watertight"] is True

    # Legacy checkpoint compat: strip ALL cortex_3d.* & cortex_3d_gate keys into a fresh dir (Windows mmap-safe) and reload with strict=False!
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "full_ckpt"
        legacy_dir = Path(td) / "legacy_ckpt"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        model.save_unified_checkpoint(ckpt_dir, include_full_backbone=False, export_nvfp4_cortical=False)
        cort_p = ckpt_dir / "omni_cortical_modules_bf16.safetensors"
        sd = load_file(str(cort_p))
        legacy_sd = {k: v.clone() for k, v in sd.items() if not k.startswith("cortex_3d.") and k != "cortex_3d_gate"}
        assert len(legacy_sd) < len(sd)
        save_file(legacy_sd, str(legacy_dir / "omni_cortical_modules_bf16.safetensors"))
        shutil.copy2(ckpt_dir / "unified_omni_config.json", legacy_dir / "unified_omni_config.json")

        bb2 = _CorticalServingBackbone(d_model=128, vocab_size=256)
        bb2.load_state_dict(bb.state_dict())
        reloaded = UnifiedOmniBrainModel.load_unified_checkpoint(legacy_dir, bb2, device="cpu", load_full_weights=False)
        reloaded.eval()
        assert float(reloaded.cortex_3d_gate.item()) == 0.0
        with torch.no_grad():
            rel_out = reloaded.forward_omni(input_ids=ids, decode_modalities=False)
        assert rel_out["pooled_hidden"].shape == base_out["pooled_hidden"].shape
        assert torch.isfinite(rel_out["pooled_hidden"]).all()


def test_harness_generate_3d_tool_and_chat_tools_untruncated_glb_media_side_channel() -> None:
    assert "generate_3d" in harness_tools.SAFE_KINDS
    assert "generate_3d" in chat_tools.MEMBER_KINDS

    member_names = {s["function"]["name"] for s in chat_tools.tool_schemas("member", None)}
    assert "harness_generate_3d" in member_names

    # Security: strict 3D MIME allowlist (reject HTML & generic octet-stream)
    assert chat_tools._safe_media_uri("data:model/gltf-binary;base64,Z2xURg==") != ""
    assert chat_tools._safe_media_uri("data:model/obj;base64,diAwIDAgMA==") != ""
    assert chat_tools._safe_media_uri("data:model/stl;base64,c29saWQ=") != ""
    assert chat_tools._safe_media_uri("data:application/x-ply;base64,cGx5Cg==") != ""
    assert chat_tools._safe_media_uri("data:application/octet-stream;base64,AAAA") == ""
    assert chat_tools._safe_media_uri("data:text/html;base64,PHNjcmlwdD4=") == ""

    # 1. Procedural zero-torch fallback path (simulating omni_factory failure) produces valid watertight .glb + .obj
    def _failing_omni():
        raise RuntimeError("offline test stub")

    with tempfile.TemporaryDirectory() as td:
        raw_res = harness_tools.execute_harness_tool(
            "harness_generate_3d",
            {"prompt": "faceted sapphire crystal", "resolution": 12, "seed": 42},
            memory=None,
            state_dir=td,
            omni_factory=_failing_omni,
        )
    assert raw_res["ok"] is True
    assert raw_res["backend"] == "omni_3d_procedural_fallback"
    assert raw_res["stats"]["is_watertight"] is True
    clean, media_items = chat_tools.extract_and_strip_media(raw_res)
    assert len(media_items) == 1
    m = media_items[0]
    assert m["kind"] == "model_3d"
    assert m["mime_type"] == "model/gltf-binary"
    assert m["filename"] == "helix-model.glb"
    glb_bytes = base64.b64decode(m["data_uri"].split(",", 1)[1])
    assert glb_bytes[:4] == b"glTF"
    assert m["downloads"] and m["downloads"][0]["mime_type"] == "model/obj"
    obj_bytes = base64.b64decode(m["downloads"][0]["data_uri"].split(",", 1)[1])
    assert b"v " in obj_bytes and b"f " in obj_bytes
    # Bulky base64 was stripped cleanly from text result so bounded_json never truncates!
    assert "data:model/gltf-binary" not in json.dumps(clean)

    # 2. Native Omni3DCortex path through chat_tools.run_tool (mocking omni_factory -> real artifacts["model_3d"])
    samples = _make_sample_mesh_bytes()
    fake_orch = Mock()
    fake_orch.generate_media.return_value = {
        "ok": True,
        "single_linked_brain": True,
        "artifacts": {
            "model_3d": {
                "kind": "model_3d",
                "label": "3D Model (GLB)",
                "filename": "helix-model.glb",
                "mime_type": "model/gltf-binary",
                "data_uri": "data:model/gltf-binary;base64," + base64.b64encode(samples["glb"]).decode("ascii"),
                "obj_data_uri": "data:model/obj;base64," + base64.b64encode(samples["obj"]).decode("ascii"),
                "ply_data_uri": "data:application/x-ply;base64," + base64.b64encode(samples["ply"]).decode("ascii"),
                "stats": {"vertex_count": 42, "face_count": 80, "is_watertight": True},
            }
        },
    }
    with tempfile.TemporaryDirectory() as td:
        outcome = chat_tools.run_tool_call(
            {
                "id": "call-3d-1",
                "type": "function",
                "function": {"name": "harness_generate_3d", "arguments": json.dumps({"prompt": "icosphere gem"})},
            },
            role="member",
            state_dir=td,
            workflow=None,
            prompt="make a 3d gem",
            omni_factory=lambda: fake_orch,
        )
    assert outcome["ok"] is True
    assert len(outcome.get("media") or []) == 1
    om = outcome["media"][0]
    assert om["kind"] == "model_3d" and om["mime_type"] == "model/gltf-binary"
    assert base64.b64decode(om["data_uri"].split(",", 1)[1]) == samples["glb"]
    assert {d["label"] for d in om["downloads"]} == {"OBJ", "PLY"}
    assert "data:model/gltf-binary" not in outcome["content"]
    assert "data:model/gltf-binary" not in outcome["preview"]


def test_ui_js_glb_and_obj_preview_parsers_in_node() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    samples = _make_sample_mesh_bytes()
    ui_txt = (REPO_ROOT / "qwen_learning" / "ui.html").read_text(encoding="utf-8")
    js_part = ui_txt.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    m_fn = re.search(
        r"function decodeDataUriBytes\(.*?\nfunction mountInteractive3DViewer\(",
        js_part,
        re.S,
    )
    assert m_fn is not None
    parser_src = m_fn.group(0).rsplit("\nfunction mountInteractive3DViewer(", 1)[0]
    glb_b64 = base64.b64encode(samples["glb"]).decode("ascii")
    obj_b64 = base64.b64encode(samples["obj"]).decode("ascii")
    harness = f"""
const assert = require('node:assert/strict');
{parser_src}
const glbBytes = decodeDataUriBytes('data:model/gltf-binary;base64,{glb_b64}');
const mGlb = parseGlbForPreview(glbBytes);
assert(mGlb !== null, 'parseGlbForPreview returned null');
assert.equal(mGlb.vertCount, 42);
assert.equal(mGlb.faceCount, 80);
assert(mGlb.colors !== null && mGlb.colors.length === 42 * 3, 'GLB vertex colors parsed');

const objBytes = decodeDataUriBytes('data:model/obj;base64,{obj_b64}');
const mObj = parseObjForPreview(new TextDecoder('utf-8').decode(objBytes));
assert(mObj !== null, 'parseObjForPreview returned null');
assert.equal(mObj.vertCount, 42);
assert.equal(mObj.faceCount, 80);
assert(mObj.colors !== null, 'OBJ vertex colors parsed');
"""
    res = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
