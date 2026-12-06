"""Multi-instance projects: named harness instances with their own state.

Each instance owns its own state directory - a fresh instance is a
completely blank organism (its own learner, memory, chat context, and
tuning store). An access policy guards the folders the model may touch:
folder_scopes are canonical-path-checked (traversal escapes are blocked),
and access_mode is full (allowed scopes are freely accessible) or ask
(an approval is required per use). Nothing here ever deletes state
files; delete_instance only drops the registry entry.

Names are optional: create_instance() with no name generates a readable,
unique adjective-noun-NN name (name_suggestion() exposes the same
generator to the operator/UI). New entries also carry the raw/unlearned
marker plus the optional parent/tier/created_by provenance used by the
company hierarchy. Older registry files without those keys keep working:
readers only ever use .get().
"""
from __future__ import annotations

import json
import os
import random
import re
import tempfile
import time
from pathlib import Path

VERSION = 1
_NAME_RE = re.compile(r"^[a-z][a-z0-9-]{1,31}$")
BUILTIN = "helix"
AUTO_NAME_ATTEMPTS = 64
MAX_CREATED_BY = 64
MAX_TIER = 9

# Readable auto-name material. Every combination is a valid _NAME_RE name,
# so an auto-generated instance is as usable as an operator-typed one.
ADJECTIVES = (
    "amber", "brisk", "calm", "clever", "cosmic", "crimson", "eager", "fleet",
    "gentle", "golden", "hidden", "humble", "jolly", "keen", "lively", "lunar",
    "mellow", "nimble", "noble", "quiet", "rapid", "silver", "steady", "sunny",
    "tidal", "vivid", "wandering", "witty",
)
NOUNS = (
    "badger", "beacon", "comet", "crane", "delta", "ember", "falcon", "ferret",
    "fox", "glacier", "harbor", "heron", "island", "jaguar", "kestrel", "lantern",
    "marten", "meadow", "otter", "panda", "quartz", "raven", "river", "summit",
    "thicket", "valley", "willow", "zephyr",
)


def instances_root() -> Path:
    root = os.environ.get("HELIX_INSTANCES_ROOT")
    return Path(root) if root else Path.cwd() / "instances-dir"


def _registry_path() -> Path:
    return instances_root() / "instances.json"


def _load() -> dict:
    path = _registry_path()
    if not path.is_file():
        return {"version": VERSION, "instances": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {"version": VERSION, "instances": []}
    if not isinstance(payload, dict) or not isinstance(payload.get("instances"), list):
        return {"version": VERSION, "instances": []}
    return payload


def _save(payload: dict) -> None:
    path = _registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError("instance names must be 2-32 chars: lowercase letters, digits, dashes")
    return name


def _occupied_names(existing=None) -> set[str]:
    """Normalize a list of names or registry entries into a name set."""
    if existing is None:
        existing = list_instances()
    elif isinstance(existing, str):
        existing = [existing]
    names: set[str] = set()
    for item in existing:
        name = item.get("name") if isinstance(item, dict) else item
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _generate_name(occupied: set[str]) -> str:
    """A readable, unused adjective-noun-NN name. Bounded: random attempts,
    then one deterministic sweep of the finite name space; ValueError only
    when every generated name is taken (an honest exhaustion)."""
    for _ in range(AUTO_NAME_ATTEMPTS):
        candidate = (f"{random.choice(ADJECTIVES)}-{random.choice(NOUNS)}-"
                     f"{random.randint(1, 99):02d}")
        if candidate not in occupied and candidate != BUILTIN:
            return candidate
    for adjective in ADJECTIVES:
        for noun in NOUNS:
            for number in range(1, 100):
                candidate = f"{adjective}-{noun}-{number:02d}"
                if candidate not in occupied:
                    return candidate
    raise ValueError("no auto-name available: the generated name space is exhausted")


def name_suggestion(existing=None) -> str:
    """Suggest a readable, currently unused instance name (adjective-noun-NN).

    The operator UI uses this for its "auto-name" option; create_instance()
    with name=None uses the same generator. "existing" may be a list of
    names or of registry entries (default: the current registry)."""
    return _generate_name(_occupied_names(existing))


def create_instance(name=None, *, folder_scopes=None, access_mode: str = "ask",
                    parent=None, tier=None, raw: bool = True,
                    created_by: str = "operator") -> dict:
    """Register a NEW blank instance with its own fresh state dir.

    name=None auto-generates a unique readable name. The entry records the
    raw/unlearned marker (a fresh instance has learned nothing yet) and the
    optional hierarchy provenance (parent name, tier, creator)."""
    registry = _load()
    if name is None:
        name = _generate_name({item.get("name") for item in registry["instances"]
                               if isinstance(item, dict)})
    else:
        name = _validate_name(name)
    if name == BUILTIN:
        raise ValueError("the builtin 'helix' instance is reserved")
    if access_mode not in ("full", "ask"):
        raise ValueError("access_mode must be 'full' or 'ask'")
    if type(raw) is not bool:
        raise ValueError("raw must be a boolean")
    if (not isinstance(created_by, str) or not created_by.strip()
            or len(created_by) > MAX_CREATED_BY):
        raise ValueError(f"created_by must be 1-{MAX_CREATED_BY} characters")
    parent_name = None
    if parent is not None:
        parent_name = _validate_name(parent)
    if tier is not None and (type(tier) is not int or not 0 <= tier <= MAX_TIER):
        raise ValueError(f"tier must be an integer from 0 through {MAX_TIER}")
    scopes = []
    if folder_scopes is not None:
        if not isinstance(folder_scopes, (list, tuple)):
            raise ValueError("folder_scopes must be a list of paths")
        scopes = [str(Path(scope)) for scope in folder_scopes]
    if any(item.get("name") == name for item in registry["instances"]):
        raise ValueError(f"instance {name!r} already exists")
    root = instances_root()
    entry = {"name": name, "state_dir": str(root / f"{name}-state"),
             "folder_scopes": scopes, "access_mode": access_mode,
             "created_at": round(time.time()),
             "raw": raw, "parent": parent_name, "tier": tier,
             "created_by": created_by.strip()}
    registry["instances"].append(entry)
    _save(registry)
    return entry


def list_instances() -> list[dict]:
    return list(_load()["instances"])


def get_instance(name: str, default_state_dir=None) -> dict:
    """Resolve an instance entry; the builtin 'helix' maps to the boot
    state dir (or a synthesized default) and is never registered."""
    if name == BUILTIN:
        for item in list_instances():
            if item.get("name") == BUILTIN:
                return item
        return {"name": BUILTIN,
                "state_dir": str(default_state_dir or instances_root() / "helix-state"),
                "folder_scopes": [], "access_mode": "ask",
                "created_at": None, "builtin": True}
    for item in list_instances():
        if item.get("name") == name:
            return item
    raise ValueError(f"no such instance: {name!r}")


def delete_instance(name: str) -> dict:
    """Drop the registry entry only; state files are never deleted."""
    name = _validate_name(name)
    if name == BUILTIN:
        raise ValueError("the builtin 'helix' instance cannot be deleted")
    registry = _load()
    before = len(registry["instances"])
    registry["instances"] = [item for item in registry["instances"]
                             if item.get("name") != name]
    if len(registry["instances"]) == before:
        raise ValueError(f"no such instance: {name!r}")
    _save(registry)
    return {"deleted": name, "state_files_untouched": True}


def allowed_path(instance: dict, path) -> bool:
    """True only when the canonical target lives INSIDE a declared scope.
    Traversal escapes (.., symlinks via resolve) are blocked."""
    if not isinstance(instance, dict):
        return False
    scopes = instance.get("folder_scopes") or []
    if not scopes:
        return False
    try:
        target = Path(path).resolve()
    except (OSError, ValueError):
        return False
    for scope in scopes:
        try:
            base = Path(scope).resolve()
        except (OSError, ValueError):
            continue
        if target == base or base in target.parents:
            return True
    return False


def needs_approval(instance: dict, path) -> bool:
    """Per the policy: ask-mode instances require approval, and any path
    outside the scopes requires approval too (the caller must then refuse
    it as blocked - see verdict())."""
    return instance.get("access_mode") == "ask" or not allowed_path(instance, path)


def verdict(instance: dict, path) -> str:
    """The three-way policy outcome: allowed (full, in scope), ask
    (in scope but approval required), blocked (outside every scope)."""
    if not allowed_path(instance, path):
        return "blocked"
    return "allowed" if instance.get("access_mode") == "full" else "ask"
