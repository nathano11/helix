"""Tests for ``qwen_learning/codec_registry.py`` (consolidation workstream 2).

The codec-name lists that already exist in the code are *discovered by static
parsing* (``ast``), so the test never imports the heavy modules just to read a
tuple, and a name added to any list without a registry entry fails here.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # AGENTS.md: CPU only

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen_learning import codec_registry as reg  # noqa: E402


# ---------------------------------------------------------------------------
# static discovery helpers
# ---------------------------------------------------------------------------
def _tree(rel: str) -> ast.Module:
    return ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)


def _strings(node: ast.AST) -> list[str]:
    """String constants of a tuple/list/set/frozenset(...)/dict-keys literal."""
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("frozenset", "set", "tuple", "list") and node.args:
        return _strings(node.args[0])
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    if isinstance(node, ast.Dict):
        return [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
    return []


def _assigned(rel: str, var: str) -> ast.AST:
    """Value node of the (module- or class-level) assignment to ``var``."""
    for node in ast.walk(_tree(rel)):
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == var for t in node.targets):
                return node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == var and node.value:
            return node.value
    raise AssertionError(f"{var} not found in {rel}")


def _list(rel: str, var: str) -> list[str]:
    names = _strings(_assigned(rel, var))
    assert names, f"{rel}:{var} yielded no names (parser out of date?)"
    return names


def _module_consts(rel: str, prefix: str, *, want: type) -> dict[str, object]:
    out = {}
    for node in _tree(rel).body:
        target = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        if target and target.startswith(prefix) and isinstance(value, ast.Constant) and isinstance(value.value, want):
            out[target] = value.value
    return out


def _kw_strings(rel: str, kw: str) -> set[str]:
    """String values of every ``kw="..."`` keyword argument in a file."""
    found = set()
    for node in ast.walk(_tree(rel)):
        if isinstance(node, ast.keyword) and node.arg == kw:
            found.update(_strings(node.value) or ([node.value.value] if isinstance(node.value, ast.Constant)
                                                  and isinstance(node.value.value, str) else []))
    return found


def _dict_kind_values(rel: str) -> set[str]:
    found = set()
    for node in ast.walk(_tree(rel)):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "kind" and isinstance(v, ast.Constant) \
                        and isinstance(v.value, str):
                    found.add(v.value)
    return found


HF = "scripts/stream_compress_hf_model.py"
MEDIA_RT = "qwen_learning/compressed_media_specialists_runtime.py"
OMNI_V2 = "qwen_learning/blackwell_omni_media_compressor_v2.py"
OMNI_STREAM = "scripts/stream_compress_omni_media.py"
GGUF = "scripts/export_helix_gguf.py"


def _discover() -> list[tuple[str, str, str]]:
    """(source description, namespace, name) for every name in every existing list."""
    items: list[tuple[str, str, str]] = []

    def add(desc: str, ns: str, names) -> None:
        for n in names:
            items.append((desc, ns, n))

    for var in ("PLE_CODECS", "UNIFIED_CODECS", "COLD_CODECS", "WARM_CODECS"):
        add(f"{HF}:{var}", "core", _list(HF, var))
    add(f"{HF}:_COLD_PAYLOAD_BPW", "core", _list(HF, "_COLD_PAYLOAD_BPW"))
    add(f"{HF}:_WARM_PAYLOAD_BPW", "core", _list(HF, "_WARM_PAYLOAD_BPW"))
    add(f"{HF}:slot kind", "core", sorted(_dict_kind_values(HF) - {"layer", "global"}))
    add(f"{MEDIA_RT}:_SUPPORTED_COMPRESSED_CODECS", "core", _list(MEDIA_RT, "_SUPPORTED_COMPRESSED_CODECS"))
    add(f"{MEDIA_RT}:quant_formats", "core", sorted(_kw_strings(MEDIA_RT, "quant_formats")))
    add("qwen_learning/vocab_ple_compressor.py:SUPPORTED_HOT_CODECS", "core",
        _list("qwen_learning/vocab_ple_compressor.py", "SUPPORTED_HOT_CODECS"))
    add("qwen_learning/adaptive_moe_efficiency.py:SUPPORTED_RESIDUAL_CODECS", "core",
        _list("qwen_learning/adaptive_moe_efficiency.py", "SUPPORTED_RESIDUAL_CODECS"))
    add(f"{OMNI_V2}:CODEC_*", "core", _module_consts(OMNI_V2, "CODEC_", want=str).values())
    add(f"{OMNI_STREAM}:codec=", "core", sorted(_kw_strings(OMNI_STREAM, "codec")))
    add(f"{OMNI_STREAM}:lane=", "lane", sorted(_kw_strings(OMNI_STREAM, "lane")))
    # GGML type ids: the constant names are the aliases
    for const in _module_consts(GGUF, "GGML_TYPE_HLX_", want=int):
        items.append((f"{GGUF}:{const}", "core", const))
    # integer-id tables live in their own namespaces
    add("qwen_learning/blackwell_cluster_vvram_fabric.py:CODEC_NAME_TO_CODE", "hlxv",
        _list("qwen_learning/blackwell_cluster_vvram_fabric.py", "CODEC_NAME_TO_CODE"))
    dual = "qwen_learning/dual_blackwell_disagg_spec_fabric.py"
    add(f"{dual}:CODEC_*", "dual",
        [c[len("CODEC_"):].lower() for c in _module_consts(dual, "CODEC_", want=int)])
    add("qwen_learning/blackwell_compressed_wire_vvram_cubin.py:WIRE_FMT_*", "wirefmt",
        _module_consts("qwen_learning/blackwell_compressed_wire_vvram_cubin.py", "WIRE_FMT_", want=str).values())
    add("qwen_learning/blackwell_elastic_kv_vvram_pager.py:KV_FORMAT_TO_CODE", "kvpage",
        _list("qwen_learning/blackwell_elastic_kv_vvram_pager.py", "KV_FORMAT_TO_CODE"))
    add("qwen_learning/blackwell_elastic_vram_uva_engine.py:QUANT_FORMAT_TO_CODE", "uva",
        _list("qwen_learning/blackwell_elastic_vram_uva_engine.py", "QUANT_FORMAT_TO_CODE"))
    add("qwen_learning/blackwell_spark_nvme_vram_expander.py:SLAB_FORMAT_NAME_TO_CODE", "slab",
        _list("qwen_learning/blackwell_spark_nvme_vram_expander.py", "SLAB_FORMAT_NAME_TO_CODE"))
    return items


DISCOVERED = _discover()


def _ids(items):
    return [f"{ns}:{name}@{desc.split('/')[-1]}" for desc, ns, name in items]


# ---------------------------------------------------------------------------
# 1. every name in every existing list resolves
# ---------------------------------------------------------------------------
def test_discovery_found_all_lists():
    sources = {desc.split(":")[0] for desc, _, _ in DISCOVERED}
    assert len(DISCOVERED) >= 110, len(DISCOVERED)
    assert {HF, MEDIA_RT, OMNI_V2, OMNI_STREAM, GGUF} <= sources


@pytest.mark.parametrize("desc,ns,name", DISCOVERED, ids=_ids(DISCOVERED))
def test_every_existing_name_is_in_the_registry(desc, ns, name):
    spec = reg.get_spec(name, namespace=ns)
    assert spec.namespace == ns, desc
    assert reg.canonical(name, namespace=ns) == spec.qualified


def test_auto_is_a_selector_not_a_codec():
    assert reg.get_spec("auto").status == "selector"
    with pytest.raises(reg.SelectorNotResolvable):
        reg.resolve("auto")


def _unique_targets() -> list[str]:
    targets = set()
    for spec in reg.list_codecs():
        if spec.target:
            targets.add(spec.target)
        if spec.loader:
            targets.add(spec.loader)
    return sorted(targets)


def _top_level_symbols(module: str) -> set[str]:
    path = REPO_ROOT / (module.replace(".", "/") + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):          # defs anywhere: methods and nested classes count for "A.b" targets
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            out.add(node.name)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            out.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.add(node.target.id)
    return out


@pytest.mark.parametrize("target", _unique_targets())
def test_target_symbol_exists_statically(target):
    module, symbol = reg.split_target(target)
    assert (REPO_ROOT / (module.replace(".", "/") + ".py")).is_file(), f"no file for {module}"
    assert symbol.split(".")[-1] in _top_level_symbols(module), f"{symbol} not defined in {module}"


@pytest.mark.skipif(os.environ.get("HELIX_REGISTRY_SKIP_IMPORT") == "1", reason="import probe disabled")
@pytest.mark.parametrize("target", _unique_targets())
def test_target_imports_on_cpu(target):
    obj = reg._import_target(target)
    assert obj is not None


def test_resolve_and_loader_api():
    assert reg.resolve("e8_tans").__name__ == "compress_e8_weight_with_tans"
    assert reg.resolve_loader("bitnet158").__name__ == "_unpack_cold_group_from_dict"
    with pytest.raises(reg.UnknownCodec):
        reg.resolve_loader("e8_2bit")          # declares no loader
    with pytest.raises(reg.UnknownCodec):
        reg.resolve("definitely_not_a_codec")


# ---------------------------------------------------------------------------
# 2. importing the registry does not import torch (subprocess, sys.modules)
# ---------------------------------------------------------------------------
_ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")


def _run(code: str) -> str:
    done = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=_ENV,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip()


def test_standalone_load_imports_no_heavy_modules():
    out = _run(
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('codec_registry_standalone', 'qwen_learning/codec_registry.py')\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['codec_registry_standalone'] = m\n"
        "spec.loader.exec_module(m)\n"
        "m.list_codecs(); m.canonical('wave22c_ultra_squeeze_v3')\n"
        "heavy = [x for x in ('torch', 'numpy', 'triton', 'safetensors', 'gmpy2', 'transformers') if x in sys.modules]\n"
        "print(','.join(heavy) or 'clean')\n")
    assert out == "clean", out


def test_package_import_does_not_import_torch():
    # `import qwen_learning.X` runs qwen_learning/__init__ which imports `arms` (numpy + gmpy2);
    # that is a known census finding and is NOT this module's doing. torch must still stay out.
    out = _run(
        "import sys\n"
        "from qwen_learning import codec_registry as r\n"
        "r.list_codecs(); r.get_spec('e8_2bit')\n"
        "print(','.join(x for x in ('torch', 'triton', 'safetensors', 'transformers') if x in sys.modules) or 'clean')\n")
    assert out == "clean", out


def test_registry_source_has_no_heavy_import_statements():
    tree = ast.parse((REPO_ROOT / "qwen_learning" / "codec_registry.py").read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert not roots & {"torch", "numpy", "triton", "safetensors", "gmpy2", "qwen_learning", "scripts"}, roots


# ---------------------------------------------------------------------------
# 3. canonical / alias round trips and namespaces
# ---------------------------------------------------------------------------
ALL_SPECS = reg.list_codecs()


@pytest.mark.parametrize("spec", ALL_SPECS, ids=[s.qualified for s in ALL_SPECS])
def test_canonical_alias_round_trip(spec):
    for key in (spec.name, *spec.aliases):
        qualified_key = key if spec.namespace == "core" else f"{spec.namespace}:{key}"
        assert reg.get_spec(qualified_key) is spec
        assert reg.canonical(qualified_key) == spec.qualified
        assert reg.canonical(key, namespace=spec.namespace) == spec.qualified
        assert reg.canonical(reg.canonical(qualified_key)) == spec.qualified     # idempotent
        assert reg.get_spec(qualified_key.upper()) is spec                       # case-insensitive
        assert reg.get_spec(f"  {qualified_key} ") is spec                       # whitespace tolerant


def test_aliases_are_not_also_canonical_names_elsewhere_in_the_namespace():
    seen: dict[tuple[str, str], str] = {}
    for spec in ALL_SPECS:
        for key in (spec.name, *spec.aliases):
            slot = (spec.namespace, key.casefold())
            assert slot not in seen, f"{key!r} claimed by {seen.get(slot)} and {spec.qualified}"
            seen[slot] = spec.qualified


def test_known_aliases():
    assert reg.canonical("wave22c_ultra_squeeze_v3") == "ultra_squeeze_v3"
    assert reg.canonical("wave14a_cross_layer_lie_transport") == "cross_layer_lie_transport"
    assert reg.canonical("wave8c_vocab_ple_e8_tans") == "ple_e8_tans"
    assert reg.canonical("cold_shared_basis_leech24_tans") == "leech24_tans"
    assert reg.canonical("cold_cross_expert_motif") == "cross_expert_motif"
    assert reg.canonical("hessian_svd_nvfp4") == "nvfp4_lorc"
    assert reg.canonical("GGML_TYPE_HLX_E8_1P6BIT") == "e8_1p6bit"
    assert reg.get_spec("fp8").name == "fp8_e4m3"


def test_wire_namespaces_do_not_merge():
    hlxv, dual = reg.get_spec("hlxv:zlib"), reg.get_spec("dual:zlib")
    assert (hlxv.code, dual.code) == (3, 1)            # the conflicting integer ids from the census
    assert hlxv.target != dual.target
    with pytest.raises(reg.UnknownCodec) as err:
        reg.get_spec("zlib")                            # bare name never falls through
    assert "hlxv:zlib" in str(err.value) and "dual:zlib" in str(err.value)
    assert reg.canonical("hlxv:passthrough") == "hlxv:raw"


def test_id_tables_match_the_code():
    rel = "qwen_learning/blackwell_cluster_vvram_fabric.py"
    consts = _module_consts(rel, "CODEC_", want=int)
    assert reg.get_spec("hlxv:zstd").code == consts["CODEC_ZSTD"]
    dual = _module_consts("qwen_learning/dual_blackwell_disagg_spec_fabric.py", "CODEC_", want=int)
    for const, value in dual.items():
        assert reg.get_spec(f"dual:{const[len('CODEC_'):].lower()}").code == value
    ggml = _module_consts(GGUF, "GGML_TYPE_HLX_", want=int)
    for const, value in ggml.items():
        assert reg.get_spec(const).ggml_type == value, const


def test_nominal_bpw_matches_the_stated_dicts():
    cold = {k: v.value for k, v in zip(_assigned(HF, "_COLD_PAYLOAD_BPW").keys,
                                       _assigned(HF, "_COLD_PAYLOAD_BPW").values)}
    warm = {k.value: v.value for k, v in zip(_assigned(HF, "_WARM_PAYLOAD_BPW").keys,
                                             _assigned(HF, "_WARM_PAYLOAD_BPW").values)}
    cold = {(k.value if isinstance(k, ast.Constant) else k): v for k, v in cold.items()}
    for table in (cold, warm):
        for name, bpw in table.items():
            assert reg.get_spec(name).bpw == pytest.approx(bpw), name


# ---------------------------------------------------------------------------
# 4. list_codecs filters and metadata sanity
# ---------------------------------------------------------------------------
def test_list_codecs_filters():
    assert {s.domain for s in reg.list_codecs()} == set(reg.DOMAINS)
    assert all(s.domain == "kv" for s in reg.list_codecs(domain="kv"))
    assert all(s.status == "live" for s in reg.list_codecs(status="live"))
    live_kv = reg.list_codecs(domain="kv", status="live")
    assert {"fractal_kv", "spectral_wavelet_kv"} <= {s.name for s in live_kv}
    assert all(s.namespace in ("hlxv", "dual", "wirefmt") for s in reg.list_codecs(domain="wire"))
    assert reg.list_codecs(domain="weights", status="selector")[0].name == "auto"
    with pytest.raises(ValueError):
        reg.list_codecs(domain="nonsense")
    with pytest.raises(ValueError):
        reg.list_codecs(status="nonsense")
    assert reg.list_codecs() == reg.list_codecs()                                   # deterministic order


def test_metadata_is_complete():
    for spec in ALL_SPECS:
        assert spec.summary, spec.qualified
        assert spec.reach, spec.qualified
        assert spec.gpu in reg.GPU_LEVELS and spec.status in reg.STATUSES
        if spec.target:
            reg.split_target(spec.target)
        if spec.bpw is not None:
            assert spec.bpw_source, f"{spec.qualified}: bpw needs a file:line source"
    assert all(s.gpu != "unverified" for s in ALL_SPECS if s.status != "selector"), \
        [s.qualified for s in ALL_SPECS if s.gpu == "unverified"]
