"""Tests for ``scripts/tool_registry_diff.py`` and ``qwen_learning/tool_aliases.py``."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # AGENTS.md: CPU only

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT = REPO_ROOT / "scripts" / "tool_registry_diff.py"
ALIASES_PATH = REPO_ROOT / "qwen_learning" / "tool_aliases.py"

_spec = importlib.util.spec_from_file_location("tool_registry_diff_under_test", SCRIPT)
diff = importlib.util.module_from_spec(_spec)
sys.modules["tool_registry_diff_under_test"] = diff
_spec.loader.exec_module(diff)

_aspec = importlib.util.spec_from_file_location("tool_aliases_under_test", ALIASES_PATH)
aliases_mod = importlib.util.module_from_spec(_aspec)
_aspec.loader.exec_module(aliases_mod)


@pytest.fixture(scope="module")
def collected():
    sources, errors = diff.collect()
    return sources, errors


@pytest.fixture(scope="module")
def report(collected):
    sources, errors = collected
    return diff.analyse(sources, errors)


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=str(REPO_ROOT), env=env,
                          capture_output=True, text=True, timeout=300)


# ---------------------------------------------------------------------------
# the script runs and is stable
# ---------------------------------------------------------------------------
def test_cli_runs_and_output_is_byte_stable(tmp_path):
    first = _run_cli("--format", "json", "--json-out", str(tmp_path / "a.json"), "--md-out", str(tmp_path / "a.md"))
    second = _run_cli("--format", "json")
    assert first.returncode == 0, first.stderr[-1500:]
    assert second.returncode == 0, second.stderr[-1500:]
    assert first.stdout == second.stdout, "two runs produced different JSON"
    assert (tmp_path / "a.json").read_text(encoding="utf-8") == first.stdout
    md = (tmp_path / "a.md").read_text(encoding="utf-8")
    assert md.startswith("# Tool registry diff")
    for heading in ("## Summary", "## Collisions", "## Missing in registry", "## Near-duplicates",
                    "## Proposed aliases", "## Canonical table"):
        assert heading in md, heading
    data = json.loads(first.stdout)
    assert {"summary", "rows", "collisions", "near_duplicates", "missing_in_registry", "aliases"} <= set(data)


def test_output_has_no_volatile_fields(report):
    text = json.dumps(report, sort_keys=True)
    assert str(REPO_ROOT) not in text                      # no absolute paths
    assert report["rows"] == sorted(report["rows"], key=lambda r: r["name"])


def test_every_source_collected_without_error(collected):
    sources, errors = collected
    assert errors == {}, errors
    assert set(sources) == set(diff.SOURCE_ROLES)


def test_expected_source_sizes(report):
    counts = report["summary"]["sources"]
    assert counts["harness_tools"] >= 80                     # census: 87 today
    assert counts["omni_harness"] == 8                       # census: separate registry of 8
    assert counts["team_mcp"] == 10
    assert counts["mcp_arms"] >= 5                           # what mcp.py really serves: solve_*
    assert report["summary"]["registry_tools"] == counts["harness_tools"]


def test_absorbed_sources_are_subsets_with_identical_schemas(collected):
    sources, _ = collected
    registry = {r["name"]: r for r in sources["harness_tools"]}
    for source, role in diff.SOURCE_ROLES.items():
        if role != "absorbed":
            continue
        for rec in sources[source]:
            assert rec["name"] in registry, f"{source}:{rec['name']} is not exposed by harness_tools"
            assert rec["schema_sha"] == registry[rec["name"]]["schema_sha"], f"schema drift: {rec['name']}"


def test_no_schema_clash_between_non_view_sources(report):
    clashes = [c for c in report["collisions"] if c["kind"] == "schema-clash"]
    assert clashes == [], clashes


def test_missing_in_registry_is_the_expected_islands(report):
    missing = {m["name"] for m in report["missing_in_registry"]}
    assert {f"omni_{n}" for n in ("image_generate", "image_edit", "3d_reconstruct", "voice_speak",
                                  "audio_music", "math_surgeon", "audio_transcribe", "spark_context_plan")} <= missing
    # nothing in the harness namespace should be unregistered
    assert not [n for n in missing if n.startswith("harness_")], missing


def test_names_are_unique_in_the_registry(collected):
    names = [r["name"] for r in collected[0]["harness_tools"]]
    assert len(names) == len(set(names))


# ---------------------------------------------------------------------------
# aliases
# ---------------------------------------------------------------------------
def test_every_alias_target_exists_in_harness_tools_schema():
    from qwen_learning.harness_tools import harness_tools_schema
    registry = {e["function"]["name"] for e in harness_tools_schema()}
    assert aliases_mod.ALIASES, "alias map is empty"
    missing = {old: tgt for old, tgt in aliases_mod.ALIASES.items() if tgt not in registry}
    assert missing == {}, missing


def test_alias_data_is_well_formed():
    assert aliases_mod.ALIASES == {k: v["target"] for k, v in aliases_mod.ALIAS_DETAILS.items()}
    for old, det in aliases_mod.ALIAS_DETAILS.items():
        assert det["fidelity"] in ("exact", "op_preset", "lossy"), old
        assert det["note"], old
        assert isinstance(det["preset_args"], dict) and isinstance(det["arg_renames"], dict), old
        assert det["source"] in ("team_mcp", "agent_hierarchy"), old
        if det["fidelity"] == "op_preset":
            assert det["preset_args"], old
        if det["fidelity"] == "exact":
            assert not det["preset_args"] and not det["arg_renames"], old
        assert old != det["target"], old
    # no chains: a target is never itself an alias
    assert not set(aliases_mod.ALIASES.values()) & set(aliases_mod.ALIASES), "alias chain"


def test_alias_old_names_exist_in_their_declared_source(collected):
    sources, _ = collected
    for old, det in aliases_mod.ALIAS_DETAILS.items():
        assert old in {r["name"] for r in sources[det["source"]]}, f"{old} is not in {det['source']} any more"


def test_alias_targets_with_op_presets_accept_that_op(collected):
    sources, _ = collected
    registry = {r["name"]: r for r in sources["harness_tools"]}
    for old, det in aliases_mod.ALIAS_DETAILS.items():
        tgt = registry[det["target"]]
        for arg, value in det["preset_args"].items():
            assert arg in tgt["params"], f"{old}: target has no argument {arg!r}"
            enum = tgt["enums"].get(arg)
            if enum is not None:
                assert str(value) in enum, f"{old}: {arg}={value!r} not in {enum}"
        for _old_arg, new_arg in det["arg_renames"].items():
            assert new_arg in tgt["params"], f"{old}: renamed argument {new_arg!r} missing on {det['target']}"
        for arg, mapping in det.get("value_map", {}).items():
            enum = tgt["enums"].get(arg)
            assert enum is not None, f"{old}: value_map on {arg!r} but the target has no enum there"
            for value in mapping.values():
                assert value is None or value in enum, f"{old}: {arg}={value!r} not in {enum}"
        for route in det.get("routes", ()):
            if route["target"] is None:
                continue                                  # explicitly unsupported branch
            rtgt = registry[route["target"]]
            for arg, value in route["preset_args"].items():
                assert arg in rtgt["params"], f"{old}: route target lacks {arg!r}"
                if arg in rtgt["enums"]:
                    assert str(value) in rtgt["enums"][arg], f"{old}: route {arg}={value!r}"
            for _o, new_arg in route.get("arg_renames", {}).items():
                assert new_arg in rtgt["params"], f"{old}: route rename {new_arg!r} missing"


def test_alias_report_in_diff_marks_all_targets_present(report):
    assert report["summary"]["aliases"] == len(aliases_mod.ALIAS_DETAILS)
    assert report["summary"]["aliases_with_missing_target"] == 0
    assert all(a["target_exists"] and a["old_exists_in_a_source"] for a in report["aliases"])


def test_aliased_old_names_are_not_reported_missing(report):
    missing = {m["name"] for m in report["missing_in_registry"]}
    assert not missing & set(aliases_mod.ALIASES)


def test_needs_decision_names_exist_where_stated(collected):
    sources, _ = collected
    every = {r["name"] for recs in sources.values() for r in recs}
    for entry in aliases_mod.NEEDS_DECISION:
        for name in entry["names"]:
            if "*" not in name:
                assert name in every, f"{name} no longer exists anywhere"


# ---------------------------------------------------------------------------
# analysis logic on synthetic input (does not depend on repo contents)
# ---------------------------------------------------------------------------
def _rec(name, params=("q",), sha=None):
    return {"name": name, "description": "", "params": sorted(params), "required": [], "enums": {},
            "schema_sha": sha or ("sha-" + ",".join(sorted(params)))}


def _empty_sources():
    return {s: [] for s in diff.SOURCE_ROLES}


def test_analyse_detects_collision_missing_and_near_duplicates():
    src = _empty_sources()
    src["harness_tools"] = [_rec("harness_generate_image", ("prompt", "seed")), _rec("harness_search")]
    src["omni_harness"] = [_rec("omni_image_generate", ("prompt", "seed")), _rec("harness_search", ("different",))]
    src["team_mcp"] = [_rec("team_unlisted")]
    rep = diff.analyse(src)
    assert [c["name"] for c in rep["collisions"]] == ["harness_search"]
    assert rep["collisions"][0]["kind"] == "schema-clash"
    assert {m["name"] for m in rep["missing_in_registry"]} == {"omni_image_generate", "team_unlisted"}
    assert any({n["a"], n["b"]} == {"harness_generate_image", "omni_image_generate"} for n in rep["near_duplicates"])
    assert [g["concept"] for g in rep["concept_groups"]] == ["image"]


def test_views_may_narrow_schemas_without_a_collision():
    src = _empty_sources()
    src["harness_tools"] = [_rec("harness_doc", ("name",), sha="full")]
    src["chat_tools_member"] = [_rec("harness_doc", ("name",), sha="narrowed")]
    rep = diff.analyse(src)
    assert rep["collisions"] == []
    assert rep["narrowed_views"] == [{"name": "harness_doc", "views": ["chat_tools_member"]}]


def test_identical_absorbed_duplicate_is_not_a_collision():
    src = _empty_sources()
    src["harness_tools"] = [_rec("harness_agent_tree", ("goal",), sha="same")]
    src["agent_hierarchy"] = [_rec("harness_agent_tree", ("goal",), sha="same")]
    assert diff.analyse(src)["collisions"] == []


def test_analyse_is_deterministic_under_input_order():
    src = _empty_sources()
    src["harness_tools"] = [_rec("harness_b"), _rec("harness_a")]
    src["omni_harness"] = [_rec("omni_z"), _rec("omni_y")]
    a = json.dumps(diff.analyse(src), sort_keys=True)
    src["harness_tools"].reverse()
    src["omni_harness"].reverse()
    # analyse() sorts per-name; sources are sorted by collect(), so sort here as collect would
    for k in src:
        src[k].sort(key=lambda r: r["name"])
    assert json.dumps(diff.analyse(src), sort_keys=True) == a


def test_normalisers_handle_openai_and_mcp_shapes():
    openai = diff._norm_openai({"type": "function", "function": {
        "name": "x", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "string"}},
                                                         "required": ["a"]}}})
    mcp = diff._norm_mcp({"name": "x", "description": "d", "inputSchema": {
        "type": "object", "properties": {"a": {"type": "string", "description": "prose is ignored"}}, "required": ["a"]}})
    assert openai["schema_sha"] == mcp["schema_sha"]            # same shape, prose ignored
    assert diff._norm_openai({"nope": 1}) is None and diff._norm_mcp({"nope": 1}) is None


# ---------------------------------------------------------------------------
# hygiene: stdlib-only, data-only
# ---------------------------------------------------------------------------
def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_script_and_alias_module_are_stdlib_only_at_top_level():
    stdlib = set(sys.stdlib_module_names)
    assert _top_level_imports(SCRIPT) <= stdlib, _top_level_imports(SCRIPT) - stdlib
    assert _top_level_imports(ALIASES_PATH) <= stdlib | {"__future__"}


def test_alias_module_is_not_wired_into_anything_yet():
    hits = []
    for base in ("qwen_learning", "scripts"):
        for path in (REPO_ROOT / base).rglob("*.py"):
            if path.name in ("tool_aliases.py", "tool_registry_diff.py"):
                continue
            if "tool_aliases" in path.read_text(encoding="utf-8", errors="ignore"):
                hits.append(str(path.relative_to(REPO_ROOT)))
    assert hits == [], f"tool_aliases is supposed to be unwired for now: {hits}"
