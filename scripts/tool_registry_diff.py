#!/usr/bin/env python3
"""Diff every tool-schema source in HELIX against the ``harness_tools`` registry.

Consolidation workstream 2 (``docs/REGISTRIES.md``).  The script itself is
stdlib-only; it imports repo modules on the CPU, lazily and per source, inside a
try/except so one broken source never hides the others.  ``CUDA_VISIBLE_DEVICES``
is set to ``-1`` before anything is imported.  Read-only: it writes nothing
unless ``--json-out`` / ``--md-out`` are given.

Sources (see ``SOURCES``):

* ``harness_tools``    the registry: ``harness_tools_schema()``
* ``agent_hierarchy`` / ``scheduler_tools`` / ``agent_app_builder`` / ``self_awareness``
                       *absorbed* sources, which ``harness_tools`` re-exports
* ``chat_tools_operator`` / ``chat_tools_member``  role-narrowed *views* over the registry (+ math tools)
* ``omni_harness``     separate registry of 8 omni tools
* ``team_mcp``         second MCP server (``TOOLS``)
* ``mcp_arms``         what ``mcp.py`` serves: ``arms.tools_schema()`` (``solve_*``; NOT harness tools)
* ``specialists``      ``tool_name`` entries of ``specialist_model_orchestrator`` (static parse)
* ``extensions``       user-declared ``ext_*`` tools (runtime state; empty unless ``--state-dir``)

Output (deterministic: sorted, no timestamps): a JSON document and a Markdown
report with, per canonical name, its sources, collisions (same name, different
schema), near-duplicates, and "missing in registry" entries (present in a
source, absent from ``harness_tools`` and not covered by an alias).

Usage::

    python scripts/tool_registry_diff.py                       # Markdown to stdout
    python scripts/tool_registry_diff.py --json-out a.json --md-out a.md
    python scripts/tool_registry_diff.py --format json
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # AGENTS.md: CPU only for every PC python process

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REGISTRY_SOURCE = "harness_tools"
# source -> role.  registry = survivor; absorbed = re-exported by harness_tools; view = narrowed
# copy of the registry (+ math); island = has its own dispatch; runtime = user state.
SOURCE_ROLES: dict[str, str] = {
    "harness_tools": "registry",
    "agent_hierarchy": "absorbed",
    "scheduler_tools": "absorbed",
    "agent_app_builder": "absorbed",
    "self_awareness": "absorbed",
    "chat_tools_operator": "view",
    "chat_tools_member": "view",
    "omni_harness": "island",
    "team_mcp": "island",
    "mcp_arms": "island",
    "specialists": "island",
    "extensions": "runtime",
}


# ---------------------------------------------------------------------------
# normalisation
# ---------------------------------------------------------------------------
def _norm_openai(entry: dict) -> dict | None:
    """OpenAI ``{"type":"function","function":{...}}`` -> normalised record."""
    fn = entry.get("function") if isinstance(entry, dict) else None
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
        return None
    params = fn.get("parameters") or {}
    return _record(fn["name"], fn.get("description", ""), params)


def _norm_mcp(entry: dict) -> dict | None:
    """MCP ``{"name","description","inputSchema"}`` -> normalised record."""
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
        return None
    return _record(entry["name"], entry.get("description", ""), entry.get("inputSchema") or {})


def _record(name: str, description: str, params: dict) -> dict:
    props = params.get("properties") if isinstance(params, dict) else {}
    props = props if isinstance(props, dict) else {}
    required = params.get("required") if isinstance(params, dict) else []
    required = sorted(str(x) for x in required) if isinstance(required, list) else []
    shape = {
        "properties": {k: _prop_shape(v) for k, v in sorted(props.items())},
        "required": required,
    }
    blob = json.dumps(shape, sort_keys=True, separators=(",", ":"), default=str)
    return {
        "name": name,
        "description": " ".join(str(description).split()),
        "params": sorted(props),
        "required": required,
        "enums": {k: sorted(map(str, v["enum"])) for k, v in sorted(props.items())
                  if isinstance(v, dict) and isinstance(v.get("enum"), list)},
        "schema_sha": hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12],
    }


def _prop_shape(value: Any) -> Any:
    """Keep what matters for a clash (type, enum, bounds); drop prose."""
    if not isinstance(value, dict):
        return str(value)
    keep = {k: value[k] for k in ("type", "enum", "minimum", "maximum", "const") if k in value}
    if "items" in value:
        keep["items"] = _prop_shape(value["items"])
    return keep


# ---------------------------------------------------------------------------
# collectors: each returns (list of normalised records, error string or "")
# ---------------------------------------------------------------------------
def _collect_harness() -> list[dict]:
    from qwen_learning.harness_tools import harness_tools_schema
    return [r for r in map(_norm_openai, harness_tools_schema()) if r]


def _collect_agent_hierarchy() -> list[dict]:
    from qwen_learning.agent_hierarchy import get_agent_hierarchy_tool_schemas
    return [r for r in map(_norm_openai, get_agent_hierarchy_tool_schemas()) if r]


def _collect_scheduler() -> list[dict]:
    from qwen_learning.scheduler_tools import get_scheduler_tool_schemas
    return [r for r in map(_norm_openai, get_scheduler_tool_schemas()) if r]


def _collect_builder() -> list[dict]:
    from qwen_learning.agent_app_builder import get_app_and_tool_builder_schemas
    return [r for r in map(_norm_openai,
                           get_app_and_tool_builder_schemas(state_dir=None, include_custom_tools=True)) if r]


def _collect_self_awareness() -> list[dict]:
    from qwen_learning.self_awareness import SelfEnvEditTool, SelfInspectTool
    return [r for r in map(_norm_openai, (SelfInspectTool.schema(use_harness_name=True),
                                          SelfEnvEditTool.schema(use_harness_name=True))) if r]


def _collect_chat(role: str) -> list[dict]:
    from qwen_learning.chat_tools import tool_schemas
    return [r for r in map(_norm_openai, tool_schemas(role, None)) if r]


def _collect_omni() -> list[dict]:
    from qwen_learning.omni_harness import omni_harness_tools_schema
    return [r for r in map(_norm_openai, omni_harness_tools_schema()) if r]


def _collect_team_mcp() -> list[dict]:
    from qwen_learning import team_mcp
    return [r for r in map(_norm_mcp, team_mcp.TOOLS) if r]


def _collect_mcp_arms() -> list[dict]:
    from qwen_learning.arms import tools_schema   # the list mcp._tools_list serves
    return [r for r in map(_norm_openai, tools_schema()) if r]


def _collect_specialists() -> list[dict]:
    """Static parse: the orchestrator builds schemas from instance state, so only names are reliable."""
    text = (REPO_ROOT / "qwen_learning" / "specialist_model_orchestrator.py").read_text(encoding="utf-8")
    names = sorted(set(re.findall(r'"tool_name":\s*"([A-Za-z0-9_]+)"', text)))
    return [{"name": n, "description": "(static parse: schema built at runtime)", "params": [], "required": [],
             "enums": {}, "schema_sha": "static"} for n in names]


def _collect_extensions(state_dir: str | None) -> list[dict]:
    if not state_dir:
        return []
    from qwen_learning import extensions
    out = []
    for declared in extensions.tools(state_dir):
        params = sorted((declared.get("parameters") or {}))
        out.append(_record(extensions.exposed_name(declared["name"]), declared.get("description", ""),
                           {"properties": {p: {"type": "string"} for p in params}, "required": []}))
    return out


def collect(state_dir: str | None = None) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Return ({source: records}, {source: error}).  Failed sources get ``[]`` plus an error."""
    collectors: dict[str, Callable[[], list[dict]]] = {
        "harness_tools": _collect_harness,
        "agent_hierarchy": _collect_agent_hierarchy,
        "scheduler_tools": _collect_scheduler,
        "agent_app_builder": _collect_builder,
        "self_awareness": _collect_self_awareness,
        "chat_tools_operator": lambda: _collect_chat("operator"),
        "chat_tools_member": lambda: _collect_chat("member"),
        "omni_harness": _collect_omni,
        "team_mcp": _collect_team_mcp,
        "mcp_arms": _collect_mcp_arms,
        "specialists": _collect_specialists,
        "extensions": lambda: _collect_extensions(state_dir),
    }
    sources: dict[str, list[dict]] = {}
    errors: dict[str, str] = {}
    for name in SOURCE_ROLES:
        try:
            sources[name] = sorted(collectors[name](), key=lambda r: r["name"])
        except Exception as exc:  # noqa: BLE001 - report, never hide the other sources
            sources[name] = []
            errors[name] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return sources, errors


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def _load_aliases() -> tuple[dict[str, dict], tuple[dict, ...]]:
    # tool_aliases is data-only; load by path so we do not depend on package __init__ side effects.
    import importlib.util
    path = REPO_ROOT / "qwen_learning" / "tool_aliases.py"
    if not path.is_file():
        return {}, ()
    spec = importlib.util.spec_from_file_location("_tool_aliases_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.ALIAS_DETAILS), tuple(mod.NEEDS_DECISION)


_PREFIXES = ("harness_", "omni_", "team_", "specialist_", "solve_", "ext_")


def _stem_tokens(name: str) -> list[str]:
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return [t for t in name.split("_") if t]


def _near_duplicate(a: dict, b: dict) -> float:
    """Heuristic score in [0, 1]; only used to *suggest* review, never to merge."""
    ta, tb = set(_stem_tokens(a["name"])), set(_stem_tokens(b["name"]))
    jac = len(ta & tb) / max(1, len(ta | tb))
    seq = difflib.SequenceMatcher(None, "_".join(sorted(ta)), "_".join(sorted(tb))).ratio()
    pa, pb = set(a["params"]), set(b["params"])
    pj = len(pa & pb) / max(1, len(pa | pb)) if (pa or pb) else 0.0
    return round(max(jac, 0.8 * seq) * 0.8 + 0.2 * pj, 3)



#: capability concept -> substrings of tool names.  A group is reported when its members come
#: from >= 2 name families (harness_ / omni_ / specialist_ / ...): the same job exposed twice.
CONCEPTS: dict[str, tuple[str, ...]] = {
    "image": ("image",),
    "speech": ("speak", "voice", "tts"),
    "music": ("music",),
    "3d": ("3d",),
    "video": ("video",),
    "custom_tool": ("create_tool", "run_custom_tool", "tool_define", "tool_remove", "tool_list"),
}


def _family(name: str) -> str:
    return name.split("_", 1)[0]


def _concept_groups(by_name: dict[str, dict[str, dict]], registry: dict[str, dict]) -> list[dict]:
    groups = []
    for concept, needles in CONCEPTS.items():
        members = sorted(n for n in by_name if any(x in n for x in needles) and not n.startswith("solve_"))
        families = sorted({_family(n) for n in members})
        if len(members) >= 2 and len(families) >= 2:
            groups.append({"concept": concept, "families": families,
                           "members": [{"name": n, "in_registry": n in registry,
                                        "sources": sorted(s for s in by_name[n]
                                                          if SOURCE_ROLES[s] != "view")} for n in members]})
    return groups


def analyse(sources: dict[str, list[dict]], errors: dict[str, str] | None = None,
            near_threshold: float = 0.6) -> dict:
    errors = errors or {}
    alias_details, needs_decision = _load_aliases()
    registry = {r["name"]: r for r in sources.get(REGISTRY_SOURCE, [])}

    # name -> {source: record}
    by_name: dict[str, dict[str, dict]] = {}
    for source, records in sources.items():
        for rec in records:
            by_name.setdefault(rec["name"], {})[source] = rec

    rows = []
    collisions = []
    missing = []
    narrowed = []
    for name in sorted(by_name):
        per_source = by_name[name]
        alias = alias_details.get(name)
        canonical = name if name in registry else (alias["target"] if alias else name)
        non_view = sorted(s for s in per_source if SOURCE_ROLES[s] != "view")
        # views (chat_tools) narrow enums on purpose, so only non-view sources can clash
        shas = {s: per_source[s]["schema_sha"] for s in non_view if per_source[s]["schema_sha"] != "static"}
        distinct = sorted(set(shas.values()))
        view_shas = {s: r["schema_sha"] for s, r in per_source.items() if SOURCE_ROLES[s] == "view"}
        if registry.get(name) and any(v != registry[name]["schema_sha"] for v in view_shas.values()):
            narrowed.append({"name": name, "views": sorted(s for s, v in view_shas.items()
                                                           if v != registry[name]["schema_sha"])})
        row = {
            "canonical": canonical,
            "name": name,
            "in_registry": name in registry,
            "alias_target": alias["target"] if alias else None,
            "sources": sorted(per_source),
            "schema_variants": max(1, len(distinct)) if distinct else 1,
            "params": {s: per_source[s]["params"] for s in sorted(per_source)},
        }
        rows.append(row)
        if len(distinct) > 1:
            collisions.append({"name": name, "kind": "schema-clash", "sources": sorted(shas),
                               "sha": {s: shas[s] for s in sorted(shas)}})
        elif len(non_view) > 1 and name not in registry:
            collisions.append({"name": name, "kind": "served-by-several-islands", "sources": non_view, "sha": shas})
        if name not in registry and not alias:
            missing.append({"name": name, "sources": sorted(per_source),
                            "roles": sorted({SOURCE_ROLES[s] for s in per_source})})

    # absorbed sources should be subsets of the registry
    absorbed_gaps = []
    for source, role in SOURCE_ROLES.items():
        if role in ("absorbed", "view"):
            absent = sorted(r["name"] for r in sources.get(source, []) if r["name"] not in registry)
            if absent and source not in errors:
                absorbed_gaps.append({"source": source, "role": role, "not_in_registry": absent})

    # near duplicates: distinct names, different sources or same source, not already alias-linked
    unique: dict[str, dict] = {}
    for name, per_source in by_name.items():
        first = sorted(per_source)[0]
        unique[name] = per_source[first]
    names = sorted(unique)
    near = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if alias_details.get(a, {}).get("target") == b or alias_details.get(b, {}).get("target") == a:
                continue
            if a.startswith(("harness_team_", "team_")) and b.startswith(("harness_team_", "team_")) \
                    and (a in alias_details or b in alias_details):
                continue
            score = _near_duplicate(unique[a], unique[b])
            same_family = _stem_tokens(a)[:1] == _stem_tokens(b)[:1] and a.split("_")[0] == b.split("_")[0] \
                and a in registry and b in registry
            if score >= near_threshold and not same_family:
                near.append({"a": a, "b": b, "score": score,
                             "sources_a": sorted(by_name[a]), "sources_b": sorted(by_name[b])})
    near.sort(key=lambda d: (-d["score"], d["a"], d["b"]))

    concept_groups = _concept_groups(by_name, registry)

    # alias fidelity: parameter overlap between the old name and its target
    alias_report = []
    for old in sorted(alias_details):
        det = alias_details[old]
        target = registry.get(det["target"])
        old_rec = next((by_name[old][s] for s in sorted(by_name.get(old, {}))), None)
        entry = {"old": old, "target": det["target"], "fidelity": det["fidelity"],
                 "target_exists": target is not None, "old_exists_in_a_source": old_rec is not None,
                 "preset_args": det["preset_args"]}
        if target and old_rec:
            renames = det.get("arg_renames", {})
            mapped = {renames.get(p, p) for p in old_rec["params"]}
            tparams = set(target["params"])
            entry["old_params_unmapped"] = sorted(mapped - tparams)
            entry["target_params_unused"] = sorted(tparams - mapped - set(det["preset_args"]))
        alias_report.append(entry)

    source_counts = {s: len(sources[s]) for s in SOURCE_ROLES}
    return {
        "summary": {
            "sources": source_counts,
            "source_roles": dict(SOURCE_ROLES),
            "source_errors": dict(sorted(errors.items())),
            "registry_tools": len(registry),
            "unique_names": len(by_name),
            "collisions": len(collisions),
            "near_duplicates": len(near),
            "concept_groups": len(concept_groups),
            "narrowed_view_schemas": len(narrowed),
            "missing_in_registry": len(missing),
            "aliases": len(alias_details),
            "aliases_with_missing_target": sum(1 for a in alias_report if not a["target_exists"]),
        },
        "rows": rows,
        "collisions": collisions,
        "near_duplicates": near,
        "concept_groups": concept_groups,
        "narrowed_views": narrowed,
        "missing_in_registry": missing,
        "absorbed_or_view_not_in_registry": absorbed_gaps,
        "aliases": alias_report,
        "needs_decision": [dict(d, names=list(d["names"])) for d in needs_decision],
    }


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def _md_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict) -> str:
    s = report["summary"]
    out = ["# Tool registry diff", "",
           "Generated by `scripts/tool_registry_diff.py` (deterministic; CPU import of the schema sources).", "",
           "## Summary", "",
           f"* registry (`harness_tools`) tools: **{s['registry_tools']}**; unique names across all sources: **{s['unique_names']}**",
           f"* collisions: **{s['collisions']}**; near-duplicates: **{s['near_duplicates']}**; capability groups: **{s['concept_groups']}**; "
           f"missing in registry (and not aliased): **{s['missing_in_registry']}**; aliases: **{s['aliases']}** "
           f"(missing target: {s['aliases_with_missing_target']})", ""]
    if s["source_errors"]:
        out += ["Source errors (source skipped):", ""]
        out += [f"* `{k}`: {v}" for k, v in s["source_errors"].items()]
        out.append("")
    out += ["## Sources", "", "| source | role | tools |", "|---|---|---|"]
    for src, role in s["source_roles"].items():
        out.append(f"| `{src}` | {role} | {s['sources'][src]} |")
    out += ["", "## Collisions (same name, different schema, or served by several islands)", ""]
    if report["collisions"]:
        out += ["| name | kind | sources | schema sha |", "|---|---|---|---|"]
        for c in report["collisions"]:
            out.append(f"| `{c['name']}` | {c['kind']} | {', '.join(c['sources'])} | "
                       f"{_md_cell(', '.join(f'{k}={v}' for k, v in c['sha'].items()))} |")
    else:
        out.append("None.")
    out += ["", "## Missing in registry (in a source, not in `harness_tools`, not aliased)", ""]
    if report["missing_in_registry"]:
        out += ["| name | sources | roles |", "|---|---|---|"]
        for m in report["missing_in_registry"]:
            out.append(f"| `{m['name']}` | {', '.join(m['sources'])} | {', '.join(m['roles'])} |")
    else:
        out.append("None.")
    if report["absorbed_or_view_not_in_registry"]:
        out += ["", "## Absorbed / view sources with names the registry does not have", ""]
        for g in report["absorbed_or_view_not_in_registry"]:
            out.append(f"* `{g['source']}` ({g['role']}): {', '.join(f'`{n}`' for n in g['not_in_registry'])}")
    out += ["", "## Near-duplicates (heuristic; review only)", ""]
    if report["near_duplicates"]:
        out += ["| a | b | score | a sources | b sources |", "|---|---|---|---|---|"]
        for n in report["near_duplicates"]:
            out.append(f"| `{n['a']}` | `{n['b']}` | {n['score']} | {', '.join(n['sources_a'])} | {', '.join(n['sources_b'])} |")
    else:
        out.append("None.")
    out += ["", "## Capability groups exposed by more than one name family (same job, several tools)", ""]
    if report["concept_groups"]:
        for g in report["concept_groups"]:
            out.append(f"* **{g['concept']}** ({', '.join(g['families'])}): " + ", ".join(
                f"`{m['name']}`" + ("" if m["in_registry"] else " (not in registry)") for m in g["members"]))
    else:
        out.append("None.")
    if report["narrowed_views"]:
        out += ["", "## Role views whose schema differs from the registry (intentional narrowing, not a clash)", ""]
        out += [f"* `{n['name']}`: {', '.join(n['views'])}" for n in report["narrowed_views"]]
    out += ["", "## Proposed aliases (data in `qwen_learning/tool_aliases.py`)", "",
            "| old | -> target | fidelity | target exists | preset args | old params with no target param | target params not covered |",
            "|---|---|---|---|---|---|---|"]
    for a in report["aliases"]:
        out.append(f"| `{a['old']}` | `{a['target']}` | {a['fidelity']} | {a['target_exists']} | "
                   f"{_md_cell(json.dumps(a['preset_args'], sort_keys=True))} | "
                   f"{_md_cell(', '.join(a.get('old_params_unmapped', [])) or '-')} | "
                   f"{_md_cell(', '.join(a.get('target_params_unused', [])) or '-')} |")
    out += ["", "## Needs a human decision (not aliases)", ""]
    for d in report["needs_decision"]:
        out.append(f"* {', '.join(f'`{n}`' for n in d['names'])}: {d['why']}")
    out += ["", "## Canonical table (every name, one row)", "",
            "| canonical | name | in registry | sources | schema variants |", "|---|---|---|---|---|"]
    for r in report["rows"]:
        out.append(f"| `{r['canonical']}` | `{r['name']}` | {'yes' if r['in_registry'] else 'no'} | "
                   f"{', '.join(r['sources'])} | {r['schema_variants']} |")
    out.append("")
    return "\n".join(out)


def run(state_dir: str | None = None) -> dict:
    sources, errors = collect(state_dir)
    return analyse(sources, errors)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--state-dir", default=None,
                    help="optional state dir whose declared ext_* tools are included (default: none)")
    ap.add_argument("--format", choices=("md", "json"), default="md", help="what to print to stdout")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args(argv)
    report = run(args.state_dir)
    md = render_markdown(report)
    js = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(js, encoding="utf-8", newline="\n")
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md, encoding="utf-8", newline="\n")
    sys.stdout.write(js if args.format == "json" else md)
    return 0 if not report["summary"]["source_errors"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
