#!/usr/bin/env python3
"""Regenerable repo census for HELIX: which modules are live, test-only or orphaned.

Stdlib only, READ-ONLY on the repository (it only runs read-only ``git`` commands
and writes a single JSON file, by default outside the repo).

What it does
------------
* Walks ``qwen_learning/ scripts/ native/ deploy/ tests/ cpp/ docker/ examples/
  .github/`` plus the root unit/config/launcher files.
* For every Python module: LOC, last commit date, module-level ("top") heavy
  imports (torch/triton/numpy/transformers/...), imports (top vs lazy), imported-by,
  string-path references, tests that import it.
* Builds one graph over *all* files (python, systemd units/timers, shell/PowerShell
  launchers, Makefile, Dockerfile, yml).  Edge kinds:
    top     module-level import (executed when the importer is imported)
    lazy    import inside a function/method (executed on demand)
    string  string literal naming a module/script path (``qwen_learning.x``,
            ``scripts/x.py``, ``x.py``) e.g. subprocess / ``-m`` / spec_from_file_location
    text    non-Python file naming a repo file (ExecStart, Makefile, docs-free)
    weak    a bare string constant equal to a module stem (registry-by-name tables)
* Seeds a BFS from the *live entry points* (CLI/serve, every unit, the named
  operator scripts, launchers...) and from the *tests*.
    live       reachable from a live entry point (strong edges)
    test-only  not live, but reachable from tests
    orphan     neither (``weak_live`` flags orphans reachable only via weak edges)
* Computes the import-time ("top" edges only) closure of each entry point and the
  heavy imports it drags in -- the real startup cost of that path.

Usage
-----
    python scripts/repo_census.py [--out PATH] [--with-collect] [--summary]

Default output: C:\\Users\\natha\\AppData\\Local\\Temp\\opencode\\census.json
(``--with-collect`` also runs ``pytest --collect-only -q`` once to count tests per file;
it imports the test modules, so it can be slow and pull in torch.)
"""

from __future__ import annotations

import argparse
import ast
import collections
import datetime as _dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path(r"C:\Users\natha\AppData\Local\Temp\opencode\census.json")

SCAN_DIRS = ["qwen_learning", "scripts", "native", "deploy", "tests", "cpp", "docker", "examples", ".github"]
ROOT_GLOBS = [
    "*.py", "*.service", "*.timer", "*.ps1", "*.sh", "Dockerfile", "pyproject.toml",
    "Makefile", "*.toml", "*.yml", "*.yaml", "RELEASE.json", "opencode.json",
]
DOC_DIRS = ["docs"]  # + root *.md : used for doc_mentions only, never as graph nodes

TEXT_SUFFIXES = {
    ".py", ".sh", ".ps1", ".service", ".timer", ".yml", ".yaml", ".toml", ".c", ".h", ".cu",
    ".cpp", ".md", ".json", ".html", ".txt", ".sudoers", ".env", ".cfg", ".ini", "",
}
BINARY_SUFFIXES = {".png", ".wav", ".mp4", ".mp3", ".tgz", ".gz", ".zip", ".bin", ".safetensors", ".pt"}
SKIP_PARTS = {"__pycache__", ".pytest_cache", "state", "state-live", "runs", ".git", "instances-dir", ".spark_tmp"}
# deploy/comfyui/evidence is recorded evidence, not code: size only
EVIDENCE_PREFIXES = ("deploy/comfyui/evidence/", "deploy/comfyui/workflows/")

HEAVY = ["torch", "triton", "numpy", "transformers", "scipy", "sympy", "cupy", "safetensors",
         "PIL", "gmpy2", "pycuda", "cuda", "bitsandbytes", "accelerate", "peft", "vllm", "onnxruntime",
         "diffusers", "soundfile", "librosa", "cv2", "pandas", "sklearn", "flash_attn", "llama_cpp"]
HEAVY_CORE = ["torch", "triton", "numpy", "transformers"]  # the four the user asked about

# Explicit live entry points beyond "every unit file" and "qwen_learning.__main__".
# (path, reason).  Anything unreferenced from these (or tests) is orphan / script-only.
EXPLICIT_ENTRIES = [
    ("qwen_learning/__main__.py", "python -m qwen_learning CLI + serve (helix.service)"),
    ("scripts/serve_compressed_5090.py", "serve compressed model on RTX 5090 (OpenAI-compatible)"),
    ("scripts/night_autonomy.py", "helix-autonomy.service"),
    ("scripts/company_tick.py", "helix-company-tick.timer"),
    ("scripts/claude_company_router.py", "hybrid Claude-company router"),
    ("scripts/local_agent.py", "local-model CLI for juniors/interns"),
    ("scripts/run_official_qwen4_benchmarks.py", "official benchmark runner"),
    ("qwen_learning/overnight_companion.py", "overnight companion"),
    ("scripts/spark_overnight_mode.py", "Spark overnight mode"),
    ("scripts/sync_repo_and_spark.py", "helix-sync.timer"),
    ("scripts/run_sleep_cycle.py", "sleep cycle (spark_sleep_maintenance.sh)"),
    ("qwen_learning/team_mcp.py", "IDE-launched MCP stdio server (docs/TEAMS.md)"),
    ("qwen_learning/team_api.py", "standalone Team Studio server (:8095 default)"),
    ("scripts/launch_helix_5090.ps1", "launch on PC"),
    ("scripts/launch_helix_spark.ps1", "launch on Spark"),
    ("Start-HELIX.ps1", "root launcher"),
    ("Start-Learning.ps1", "root launcher"),
    ("start-learning.sh", "root launcher"),
    ("Connect-Spark.ps1", "root launcher"),
    ("scripts/spark_deploy.sh", "deploy to Spark"),
    ("scripts/spark_deploy.ps1", "deploy to Spark"),
    ("scripts/spark_preflight.py", "Spark preflight"),
    ("scripts/piper_int8_daemon.py", "TTS daemon"),
    ("scripts/ui_exec_agent.py", "UI exec agent"),
    ("Dockerfile", "root image"),
    ("docker/Dockerfile.helix-ultimate", "ultimate image"),
    ("deploy/gpu/Dockerfile", "gpu-lab image"),
    ("deploy/comfyui/Dockerfile", "comfyui image"),
    ("deploy/comfyui/music/music_server.py", "comfyui music server"),
    ("native/Makefile", "native build"),
    ("cpp/helix_ggml/README.md", "ggml patch docs (build entry)"),
    (".github/workflows/ci.yml", "CI"),
    ("pyproject.toml", "installed `helix` console script + package layout"),
]

# A string naming a repo file only counts as a *launch* edge ("string") if the importing file can
# actually launch/load code; otherwise it is a catalog/log/message mention and becomes a weak edge.
DYNAMIC_TOKENS = ("subprocess", "importlib", "runpy", "Popen", "os.exec", "spec_from_file_location",
                  "import_module", "__import__", "os.system", "shlex")
STEM_RE = re.compile(r"^[a-z][a-z0-9_]{5,}$")
TEXT_MOD_RE = re.compile(r"qwen_learning[./\\]([A-Za-z0-9_]+)(?:[./\\]([A-Za-z0-9_]+))?")
TEXT_FROM_RE = re.compile(r"from\s+qwen_learning(?:\.vendor)?\s+import\s+([A-Za-z0-9_,\s]+)")
TEXT_M_RE = re.compile(r"-m\s+qwen_learning(?![.\w])")
TEXT_FILE_RE = re.compile(r"[\w\-./\\@%{}$]+\.(?:py|sh|ps1|service|timer|c|h|cu|cpp|html|yml|json)\b")
UNIT_REF_RE = re.compile(r"^(?:Unit|Wants|Requires|After|Before|BindsTo)\s*=\s*(.+)$", re.M)


def run_git(args):
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=300)
        return out.stdout
    except Exception:  # noqa: BLE001
        return ""


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def list_files():
    tracked = set(run_git(["ls-files"]).splitlines())
    untracked = set(run_git(["ls-files", "-o", "--exclude-standard"]).splitlines())
    allf = (tracked | untracked)
    keep = set()
    for f in allf:
        parts = f.split("/")
        if any(p in SKIP_PARTS for p in parts[:-1]):
            continue
        if len(parts) == 1:
            if any(Path(f).match(g) for g in ROOT_GLOBS):
                keep.add(f)
        elif parts[0] in SCAN_DIRS:
            keep.add(f)
    # untracked directories: ls-files -o already expands files; ensure existing files only
    keep = {f for f in keep if (ROOT / f).is_file()}
    return sorted(keep), tracked, untracked


def last_commit_dates():
    """One pass over history: first appearance of a path in `git log` == last commit."""
    out = run_git(["log", "--name-only", "--format=@@%cs", "--no-renames"])
    dates, cur = {}, None
    for line in out.splitlines():
        if line.startswith("@@"):
            cur = line[2:]
        elif line.strip() and line not in dates:
            dates[line.strip()] = cur
    return dates


def classify_kind(path: str) -> str:
    p = Path(path)
    suf = p.suffix.lower()
    if path.startswith(EVIDENCE_PREFIXES):
        return "evidence"
    if path.startswith("tests/"):
        if suf == ".py":
            return "test" if p.name.startswith("test_") else "test_helper"
        return "test_data"
    if suf in BINARY_SUFFIXES:
        return "binary"
    if suf == ".py":
        if path.startswith("qwen_learning/"):
            return "library"
        if path.startswith("scripts/"):
            return "script"
        return "py_other"
    if suf in (".service", ".timer"):
        return "unit"
    if suf in (".sh", ".ps1"):
        return "launcher"
    if suf in (".c", ".h", ".cu", ".cpp"):
        return "native"
    if p.name in ("Dockerfile", "Makefile") or suf in (".yml", ".yaml", ".toml"):
        return "config"
    if suf == ".json":
        return "data"
    if suf == ".html":
        return "asset"
    return "other"


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""


class ImportVisitor(ast.NodeVisitor):
    """Collect imports with a top/lazy flag and string constants."""

    def __init__(self):
        self.depth = 0
        self.imports = []  # (kind, module_or_None, level, names)
        self.strings = []
        self.docstring_ids = set()

    def _mark_doc(self, node):
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)):
            self.docstring_ids.add(id(body[0].value))

    def visit_Module(self, node):
        self._mark_doc(node)
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self._mark_doc(node)
        self.generic_visit(node)

    def _fn(self, node):
        self._mark_doc(node)
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _fn

    def visit_Import(self, node):
        kind = "top" if self.depth == 0 else "lazy"
        for a in node.names:
            self.imports.append((kind, a.name, 0, []))

    def visit_ImportFrom(self, node):
        kind = "top" if self.depth == 0 else "lazy"
        self.imports.append((kind, node.module, node.level, [a.name for a in node.names]))

    def visit_Constant(self, node):
        if isinstance(node.value, str) and 3 <= len(node.value) <= 600 and id(node) not in self.docstring_ids:
            self.strings.append(node.value)


def parse_py(path: Path):
    text = read_text(path)
    loc = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    sloc = sum(1 for ln in text.splitlines() if ln.strip())
    info = {"loc": loc, "sloc": sloc, "parse_error": None, "imports": [], "strings": [],
            "has_main": "__name__" in text and "__main__" in text, "docstring": ""}
    try:
        tree = ast.parse(text, filename=str(path))
    except (SyntaxError, ValueError) as exc:
        info["parse_error"] = str(exc)[:120]
        return info, text
    v = ImportVisitor()
    v.visit(tree)
    info["imports"], info["strings"] = v.imports, v.strings
    info["dynamic"] = any(tok in text for tok in DYNAMIC_TOKENS)
    doc = ast.get_docstring(tree) or ""
    info["docstring"] = " ".join(doc.split())[:240]
    return info, text


class Graph:
    def __init__(self, files):
        self.files = set(files)
        # stem -> candidate .py files; basename -> candidate files (any suffix)
        self.by_base = collections.defaultdict(list)
        for f in files:
            self.by_base[Path(f).name].append(f)
        self.edges = collections.defaultdict(lambda: collections.defaultdict(set))

    def add(self, src, dst, kind):
        if dst and dst != src and dst in self.files:
            self.edges[src][dst].add(kind)

    def resolve_module(self, mod: str, here: str):
        """Dotted absolute module name -> repo file (or None)."""
        parts = mod.split(".")
        cands = []
        if parts[0] in ("qwen_learning", "scripts", "tests"):
            base = "/".join(parts)
            cands += [base + ".py", base + "/__init__.py"]
        else:
            # bare sibling import (scripts/ and tests/ add their own dir to sys.path)
            d = str(Path(here).parent.as_posix())
            base = "/".join(parts)
            cands += [f"{d}/{base}.py", f"{d}/{base}/__init__.py"]
            cands += [f"scripts/{base}.py", f"tests/{base}.py"]
        for c in cands:
            if c in self.files:
                return c
        return None

    def resolve_relative(self, here: str, level: int, module: str | None, names):
        pkg_dir = Path(here).parent
        for _ in range(level - 1):
            pkg_dir = pkg_dir.parent
        out = []
        base = pkg_dir.as_posix()
        if module:
            m = base + "/" + module.replace(".", "/")
            for c in (m + ".py", m + "/__init__.py"):
                if c in self.files:
                    out.append(c)
                    break
            # `from .mod import name` may also be a submodule, ignore
        else:
            for n in names:
                for c in (f"{base}/{n}.py", f"{base}/{n}/__init__.py"):
                    if c in self.files:
                        out.append(c)
                        break
            init = f"{base}/__init__.py"
            if init in self.files:
                out.append(init)
        return out


def scan_text_refs(g: Graph, src: str, text: str, kind: str):
    """Edges from textual references (non-python files, and python string constants)."""
    for m in TEXT_MOD_RE.finditer(text):
        a, b = m.group(1), m.group(2)
        for cand in ([f"qwen_learning/{a}/{b}.py"] if b else []) + [f"qwen_learning/{a}.py"]:
            if cand in g.files:
                g.add(src, cand, kind)
                break
    for m in TEXT_FROM_RE.finditer(text):
        for n in re.split(r"[,\s]+", m.group(1)):
            for cand in (f"qwen_learning/{n}.py", f"qwen_learning/vendor/{n}.py"):
                if cand in g.files:
                    g.add(src, cand, kind)
    if TEXT_M_RE.search(text) and "qwen_learning/__main__.py" in g.files:
        g.add(src, "qwen_learning/__main__.py", kind)
    for m in TEXT_FILE_RE.finditer(text):
        tok = m.group(0).replace("\\", "/")
        if "$" in tok or "{" in tok or "%" in tok:
            tok = re.sub(r".*[}$%]\w*/?", "", tok) if False else tok
        base = tok.rsplit("/", 1)[-1]
        cands = g.by_base.get(base, [])
        if not cands:
            continue
        # prefer candidates whose path is a suffix of the token
        exact = [c for c in cands if tok.endswith(c) or c.endswith(tok.lstrip("./"))]
        for c in (exact or cands):
            g.add(src, c, kind)


def bfs(g: Graph, seeds, kinds=None):
    """Return {node: parent} for nodes reachable from seeds following edges whose kind-set
    intersects `kinds` (None = any)."""
    parent = {s: None for s in seeds if s in g.files}
    dq = collections.deque(parent)
    while dq:
        n = dq.popleft()
        for d, ks in g.edges.get(n, {}).items():
            if d in parent:
                continue
            if kinds is not None and not (ks & kinds):
                continue
            parent[d] = n
            dq.append(d)
    return parent


def chain(parent, node, limit=7):
    out, cur = [], node
    while cur is not None and len(out) < 60:
        out.append(cur)
        cur = parent.get(cur)
    out.reverse()
    if len(out) > limit:
        out = out[:2] + ["..."] + out[-(limit - 3):]
    return out


def near_duplicates(py_files):
    """Name-similarity clusters (token Jaccard) within qwen_learning/ and scripts/."""
    toks = {}
    for f in py_files:
        if f.startswith(("qwen_learning/", "scripts/")):
            toks[f] = set(Path(f).stem.split("_")) - {"py"}
    items = sorted(toks)
    clusters = []
    seen = set()
    for i, a in enumerate(items):
        if a in seen:
            continue
        grp = [a]
        for b in items[i + 1:]:
            if b in seen or Path(a).parent != Path(b).parent:
                continue
            inter = toks[a] & toks[b]
            union = toks[a] | toks[b]
            if len(inter) >= 3 and len(inter) / len(union) >= 0.6:
                grp.append(b)
        if len(grp) > 1:
            seen.update(grp)
            clusters.append(grp)
    families = collections.defaultdict(list)
    for f in py_files:
        stem = Path(f).stem
        m = re.match(r"^(blackwell|omni|hlx|helix|taurus|sigil|split_brain|ultra_squeeze|live|learned|fused|gpu|spark|qwen4)_", stem)
        if m:
            families[m.group(1)].append(f)
    dup_names = collections.defaultdict(list)
    for f in py_files:
        dup_names[Path(f).name].append(f)
    return {
        "name_clusters": clusters,
        "prefix_families": {k: sorted(v) for k, v in families.items() if len(v) > 2},
        "same_filename_multiple_dirs": {k: v for k, v in dup_names.items() if len(v) > 1 and k != "__init__.py"},
        "versioned_names": sorted(f for f in py_files if re.search(r"_v\d+\b|_v\d+_|overdrive|_final|_turbo|_super", Path(f).stem)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--with-collect", action="store_true", help="run pytest --collect-only -q for per-file test counts")
    ap.add_argument("--summary", action="store_true", help="print a short summary to stdout")
    args = ap.parse_args()

    files, tracked, untracked = list_files()
    dates = last_commit_dates()
    g = Graph(files)

    nodes = {}
    pyinfo = {}
    texts = {}
    for f in files:
        p = ROOT / f
        kind = classify_kind(f)
        n = {"path": f, "kind": kind, "bytes": p.stat().st_size, "tracked": f in tracked,
             "last_commit": dates.get(f) if f in tracked else None}
        if f not in tracked:
            n["last_commit"] = "untracked(mtime " + _dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d") + ")"
        nodes[f] = n
        if kind in ("binary", "evidence"):
            n["loc"] = None
            continue
        if p.suffix.lower() == ".py":
            info, text = parse_py(p)
            pyinfo[f] = info
            texts[f] = text
            n["loc"], n["sloc"] = info["loc"], info["sloc"]
            n["has_main"] = info["has_main"]
            n["docstring"] = info["docstring"]
            if info["parse_error"]:
                n["parse_error"] = info["parse_error"]
        else:
            text = read_text(p) if p.stat().st_size < 3_000_000 else ""
            texts[f] = text
            n["loc"] = text.count("\n") + (1 if text and not text.endswith("\n") else 0)

    # ---- edges -------------------------------------------------------------
    stems = {}
    for f in files:
        if f.endswith(".py"):
            stems.setdefault(Path(f).stem, []).append(f)

    for f, info in pyinfo.items():
        # importing anything in qwen_learning runs its __init__
        if f.startswith("qwen_learning/") and f != "qwen_learning/__init__.py":
            g.add(f, "qwen_learning/__init__.py", "top")
        if f.startswith("qwen_learning/vendor/"):
            g.add(f, "qwen_learning/vendor/__init__.py", "top")
        heavy_top, heavy_lazy = set(), set()
        for kind, mod, level, names in info["imports"]:
            if level:
                for c in g.resolve_relative(f, level, mod, names):
                    g.add(f, c, kind)
                if mod:  # also `from .x import submodule`
                    for c in g.resolve_relative(f, level, None, [mod.split(".")[0]]):
                        g.add(f, c, kind)
                continue
            if not mod:
                continue
            root = mod.split(".")[0]
            if root in HEAVY:
                (heavy_top if kind == "top" else heavy_lazy).add(root)
                continue
            hit = g.resolve_module(mod, f)
            if hit:
                g.add(f, hit, kind)
            # `from pkg import submodule`
            if root in ("qwen_learning", "scripts", "tests") or hit is None:
                for n in names:
                    h2 = g.resolve_module(f"{mod}.{n}", f)
                    if h2:
                        g.add(f, h2, kind)
                    elif mod in ("qwen_learning", "qwen_learning.vendor"):
                        pass
            # `import a.b.c` imports a and a.b too
            if "." in mod:
                parts = mod.split(".")
                for i in range(1, len(parts)):
                    h3 = g.resolve_module(".".join(parts[:i]), f)
                    if h3:
                        g.add(f, h3, kind)
        nodes[f]["heavy_top"] = sorted(heavy_top)
        nodes[f]["heavy_lazy"] = sorted(heavy_lazy - heavy_top)
        # string references (strong) and weak bare-stem constants
        if f == "scripts/repo_census.py":  # this tool names every file as data; never an edge source
            continue
        strong_text = "\n".join(s for s in info["strings"] if ("qwen_learning" in s or ".py" in s or ".sh" in s))
        scan_text_refs(g, f, strong_text, "string" if info.get("dynamic") else "weak")
        for s in set(info["strings"]):
            if STEM_RE.match(s) and s in stems and s != Path(f).stem:
                for c in stems[s]:
                    g.add(f, c, "weak")

    for f, text in texts.items():
        if f in pyinfo or not text:
            continue
        k = nodes[f]["kind"]
        if k in ("data", "asset", "evidence", "test_data", "binary"):
            continue
        scan_text_refs(g, f, text, "text")
        if f.endswith(".timer") or f.endswith(".service"):
            for m in UNIT_REF_RE.finditer(text):
                for tok in re.split(r"\s+", m.group(1).strip()):
                    for c in g.by_base.get(tok, []):
                        g.add(f, c, "text")
    # unit templates: helix-worker@.service is started as helix-worker@<id>.service
    for f in files:
        if f.endswith("@.service"):
            pass

    # ---- seeds -----------------------------------------------------------
    entries = {}
    for f in files:
        if nodes[f]["kind"] == "unit":
            entries[f] = "systemd unit/timer (" + ("repo root" if "/" not in f else "deploy/") + ")"
    for f, why in EXPLICIT_ENTRIES:
        if f in g.files:
            entries[f] = why
    # shell launchers named in docs are not auto-entries; units reach them via text edges
    live_strong = bfs(g, entries, {"top", "lazy", "string", "text"})
    live_weak = bfs(g, entries, {"top", "lazy", "string", "text", "weak"})
    live_nostr = bfs(g, entries, {"top", "lazy", "text"})  # conservative: python string refs ignored
    live_top = bfs(g, entries, {"top", "text"})  # import-time + launcher edges only (no lazy/string)
    reach_from = collections.defaultdict(list)
    for e in entries:
        for n_ in bfs(g, [e], {"top", "lazy", "string", "text"}):
            reach_from[n_].append(e)
    tests_seeds = [f for f in files if nodes[f]["kind"] == "test"]
    test_reach = bfs(g, tests_seeds, {"top", "lazy", "string", "text"})

    # reverse maps
    imported_by = collections.defaultdict(lambda: collections.defaultdict(set))
    for s, ds in g.edges.items():
        for d, ks in ds.items():
            imported_by[d][s] |= ks

    # tests that reach each file (transitive) and direct importers among tests
    tested_trans = collections.defaultdict(set)
    for t in tests_seeds:
        for n in bfs(g, [t], {"top", "lazy", "string", "text"}):
            if n != t:
                tested_trans[n].add(t)

    # doc mentions
    doc_texts = {}
    for p in ROOT.glob("*.md"):
        if p.name != "AGENT_NOTEBOARD.md":
            doc_texts[p.name] = read_text(p)
    for d in DOC_DIRS:
        for p in (ROOT / d).glob("*.md"):
            doc_texts["docs/" + p.name] = read_text(p)
    doc_tokens = {k: set(re.findall(r"[A-Za-z0-9_\-]+(?:\.[A-Za-z0-9]+)?", v)) for k, v in doc_texts.items()}
    notebook_tokens = set()
    nb = ROOT / "AGENT_NOTEBOARD.md"
    if nb.exists():
        notebook_tokens = set(re.findall(r"[A-Za-z0-9_\-]+(?:\.[A-Za-z0-9]+)?", read_text(nb)))

    def doc_hits(f):
        base = Path(f).name
        stem = Path(f).stem
        hits = [d for d, toks in doc_tokens.items() if base in toks or (len(stem) > 6 and stem in toks)]
        return hits

    # ---- per-node output ---------------------------------------------------
    for f, n in nodes.items():
        k = n["kind"]
        n["imports"] = sorted(d for d, ks in g.edges.get(f, {}).items() if ks & {"top", "lazy"})
        n["imports_top"] = sorted(d for d, ks in g.edges.get(f, {}).items() if "top" in ks)
        n["string_refs"] = sorted(d for d, ks in g.edges.get(f, {}).items() if ks & {"string", "text"} and not ks & {"top", "lazy"})
        n["weak_refs"] = sorted(d for d, ks in g.edges.get(f, {}).items() if ks == {"weak"})
        ib = imported_by.get(f, {})
        n["imported_by"] = sorted(s for s, ks in ib.items() if ks & {"top", "lazy"} and nodes[s]["kind"] not in ("test", "test_helper"))
        n["referenced_by"] = sorted(s for s, ks in ib.items() if ks & {"string", "text"} and not ks & {"top", "lazy"} and nodes[s]["kind"] not in ("test", "test_helper"))
        n["weak_referenced_by"] = sorted(s for s, ks in ib.items() if ks == {"weak"})
        direct_tests = sorted(s for s, ks in ib.items() if nodes[s]["kind"] in ("test", "test_helper") and ks & {"top", "lazy", "string", "text"})
        n["tested_by"] = direct_tests
        n["tested_by_transitive_count"] = len(tested_trans.get(f, ()))
        n["doc_mentions"] = doc_hits(f)
        n["notebook_mentions"] = (Path(f).name in notebook_tokens) or (Path(f).stem in notebook_tokens and len(Path(f).stem) > 6)

        if k in ("evidence", "binary", "data", "asset", "test_data", "other"):
            n["status"] = "data"
            continue
        if k in ("test", "test_helper"):
            n["status"] = "test"
            continue
        if f in entries:
            n["status"] = "live"
            n["live_via"] = ["ENTRY: " + entries[f]]
            n["is_entry"] = True
        elif f in live_strong:
            n["status"] = "live"
            n["live_via"] = chain(live_strong, f)
            n["live_import_time"] = f in live_top
            n["live_without_string_edges"] = f in live_nostr
        elif f in test_reach:
            n["status"] = "test-only"
            n["test_via"] = chain(test_reach, f)
        else:
            n["status"] = "orphan"
            n["weak_live"] = f in live_weak
            if n["weak_live"]:
                n["live_via_weak"] = chain(live_weak, f)
        if n["status"] == "live":
            n["live_from"] = sorted(reach_from.get(f, []))[:12]
            n["live_from_count"] = len(reach_from.get(f, []))

    # ---- import-time cost per entry ---------------------------------------
    heavy_cost = {}
    top_entries = [f for f in entries if f.endswith(".py")]
    for e in sorted(top_entries):
        clo = bfs(g, [e], {"top"})
        heavy = collections.defaultdict(list)
        for m in clo:
            for h in nodes[m].get("heavy_top", []):
                heavy[h].append(m)
        full = bfs(g, [e], {"top", "lazy", "string"})
        heavy_lazy_set = set()
        for m in full:
            heavy_lazy_set |= set(nodes[m].get("heavy_top", [])) | set(nodes[m].get("heavy_lazy", []))
        heavy_cost[e] = {
            "import_time_modules": len(clo),
            "import_time_heavy": {h: sorted(v)[:12] for h, v in heavy.items()},
            "import_time_heavy_core": sorted(set(heavy) & set(HEAVY_CORE)),
            "all_reachable_modules": len(full),
            "all_reachable_heavy": sorted(heavy_lazy_set),
        }
    # live modules that import heavy libs at module level (hot-path cost)
    live_heavy_top = {h: sorted(f for f in nodes if nodes[f]["status"] == "live" and h in nodes[f].get("heavy_top", []))
                      for h in HEAVY}
    live_heavy_top = {h: v for h, v in live_heavy_top.items() if v}

    # ---- optional pytest counts ------------------------------------------
    if args.with_collect:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")  # never touch the GPU (AGENTS.md)
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        counts = collections.Counter()
        for ln in out.stdout.splitlines():
            if "::" in ln:
                counts[ln.split("::", 1)[0].replace("\\", "/")] += 1
        for f in nodes:
            if nodes[f]["kind"] == "test":
                nodes[f]["test_count"] = counts.get(f, 0)
        collect_info = {"returncode": out.returncode, "total": sum(counts.values()), "tail": out.stdout.strip().splitlines()[-3:] + out.stderr.strip().splitlines()[-3:]}
    else:
        collect_info = None

    # ---- summary -------------------------------------------------------------
    def tally(pred):
        c = collections.Counter(nodes[f]["status"] for f in nodes if pred(nodes[f]))
        return dict(c)

    summary = {
        "by_kind": dict(collections.Counter(n["kind"] for n in nodes.values())),
        "status_all_code": tally(lambda n: n["kind"] in ("library", "script", "py_other", "native", "launcher", "unit", "config")),
        "status_qwen_learning": tally(lambda n: n["kind"] == "library"),
        "status_scripts_py": tally(lambda n: n["kind"] == "script"),
        "status_native": tally(lambda n: n["kind"] == "native"),
        "status_launchers_units_config": tally(lambda n: n["kind"] in ("launcher", "unit", "config")),
        "live_import_time_vs_lazy_library": {
            "import_time": sum(1 for n in nodes.values() if n["kind"] == "library" and n.get("live_import_time")),
            "lazy_or_string_only": sum(1 for n in nodes.values() if n["kind"] == "library" and n["status"] == "live" and not n.get("live_import_time")),
        },
        "live_library_needing_string_edge": sorted(
            f for f, n in nodes.items()
            if n["kind"] == "library" and n["status"] == "live" and not n.get("live_without_string_edges") and not n.get("is_entry")),
        "live_only_via_single_entry": {
            e: sorted(f for f, n in nodes.items() if n["status"] == "live" and n["kind"] == "library" and n.get("live_from") == [e])
            for e in entries if any(n["status"] == "live" and n["kind"] == "library" and n.get("live_from") == [e] for n in nodes.values())
        },
        "total_loc_library": sum(n["loc"] or 0 for n in nodes.values() if n["kind"] == "library"),
        "orphan_loc_library": sum(n["loc"] or 0 for n in nodes.values() if n["kind"] == "library" and n["status"] == "orphan"),
        "test_only_loc_library": sum(n["loc"] or 0 for n in nodes.values() if n["kind"] == "library" and n["status"] == "test-only"),
        "live_loc_library": sum(n["loc"] or 0 for n in nodes.values() if n["kind"] == "library" and n["status"] == "live"),
        "orphans_with_weak_live": sorted(f for f, n in nodes.items() if n.get("weak_live")),
        "largest_orphans": [(f, n["loc"]) for f, n in sorted(
            ((f, n) for f, n in nodes.items() if n["status"] == "orphan" and n["kind"] in ("library", "script")),
            key=lambda kv: -(kv[1]["loc"] or 0))[:40]],
        "largest_test_only": [(f, n["loc"]) for f, n in sorted(
            ((f, n) for f, n in nodes.items() if n["status"] == "test-only" and n["kind"] in ("library", "script")),
            key=lambda kv: -(kv[1]["loc"] or 0))[:25]],
        "live_modules_with_heavy_top": live_heavy_top,
        "pytest_collect": collect_info,
        "n_entry_points": len(entries),
    }
    result = {
        "meta": {
            "generated": _dt.datetime.now().isoformat(timespec="seconds"),
            "git_head": run_git(["rev-parse", "--short", "HEAD"]).strip(),
            "files_scanned": len(files),
            "untracked_files": sorted(f for f in files if f not in tracked),
            "edge_kinds": "top|lazy|string|text|weak; live/test-only use top,lazy,string,text only",
            "caveat": "dynamic imports with computed names are invisible; weak_live marks orphans named only as bare strings",
        },
        "entry_points": entries,
        "summary": summary,
        "heavy_cost_by_entry": heavy_cost,
        "duplicates": near_duplicates([f for f in files if f.endswith(".py")]),
        "modules": nodes,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(result, indent=1, default=list), encoding="utf-8")
    print(f"wrote {outp} ({len(nodes)} files, {len(entries)} entry points)")
    if args.summary:
        for k in ("by_kind", "status_all_code", "status_qwen_learning", "status_scripts_py", "status_native",
                  "total_loc_library", "live_loc_library", "test_only_loc_library", "orphan_loc_library"):
            print(f"{k}: {summary[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
