"""The central settings registry: provenance, persistence, secrets, honesty.

These tests cover the registry's completeness against the code it describes,
effective-value resolution (override > environment > default), kind
coercion, atomic persistence, corrupt/oversized/forged-file tolerance,
audit events, secret redaction, the environment bridge, and the CLI wiring.
"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import audit, settings
from qwen_learning.settings import (REGISTRY, apply_to_environ, enabled, get,
                                    health, list_settings, registry, reset,
                                    set as set_setting, summary, toggle)

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_KEYS = {"name", "env", "kind", "default", "description", "scope",
              "persistable"}
ROW_KEYS = ENTRY_KEYS | {"value", "source"}
HELIX_TOKEN = re.compile(r"HELIX_[A-Z0-9_]+")
STATE_SUFFIXES = {".py", ".ps1", ".sh", ".service"}
WAVE_DEFAULTS = {
    "company_mode": True,
    "autonomy_enabled": True,
    "autonomy_mode": "full",
    "autonomy_cycles": 0,
    "autonomy_sleep": 180,
    "tool_policy": True,
    "multiuser": True,
    "extensions": True,
    "company_workers": True,
    "company_worker_rounds": 4,
    "company_worker_sleep": 30,
    "company_worker_max_cycles": 0,
}
WAVE_INT_NAMES = {"autonomy_cycles", "autonomy_sleep", "company_worker_rounds",
                  "company_worker_sleep", "company_worker_max_cycles"}


class SettingsCase(unittest.TestCase):
    """A clean environment, a clean env bridge, and an isolated state dir."""

    def setUp(self):
        env_patch = mock.patch.dict(os.environ, {}, clear=True)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        bridge_patch = mock.patch.dict(settings._ORIGINAL_ENV, {}, clear=True)
        bridge_patch.start()
        self.addCleanup(bridge_patch.stop)
        self.root = tempfile.mkdtemp(prefix="helix-settings-")
        self.addCleanup(shutil.rmtree, self.root, True)

    def state_file(self):
        return Path(self.root) / "settings.json"

    def write_state(self, payload):
        text = payload if isinstance(payload, str) else json.dumps(payload)
        self.state_file().write_text(text, encoding="utf-8")

    def write_overrides(self, overrides):
        self.write_state({"version": 1, "overrides": overrides})

    def audit_entries(self):
        return audit.read_audit(self.root, tail=50)


# ---------------------------------------------------------------------------
# the registry describes the code
# ---------------------------------------------------------------------------
class RegistryShapeTests(unittest.TestCase):
    def test_every_entry_has_the_documented_shape(self):
        self.assertGreater(len(REGISTRY), 0)
        for entry in REGISTRY:
            with self.subTest(name=entry.get("name")):
                self.assertEqual(set(entry), ENTRY_KEYS)
                self.assertIn(entry["kind"], settings.KINDS)
                self.assertIn(entry["scope"], settings.SCOPES)
                self.assertIs(type(entry["persistable"]), bool)
                self.assertIs(type(entry["description"]), str)
                self.assertTrue(entry["description"].strip())
                self.assertLessEqual(len(entry["description"]),
                                     settings.MAX_DESCRIPTION_CHARS)

    def test_names_are_lowercase_keys_of_their_environment_names(self):
        seen_names, seen_envs = {}, {}
        for entry in REGISTRY:
            name, env = entry["name"], entry["env"]
            with self.subTest(name=name):
                self.assertRegex(name, r"^[a-z][a-z0-9_]*$")
                self.assertFalse(name.startswith("helix_"))
                self.assertEqual(env, "HELIX_" + name.upper())
                self.assertNotIn(name, seen_names)
                self.assertNotIn(env, seen_envs)
                seen_names[name] = entry["kind"]
                seen_envs[env] = True

    def test_defaults_have_their_declared_kind(self):
        for entry in REGISTRY:
            with self.subTest(name=entry["name"]):
                kind, default = entry["kind"], entry["default"]
                if kind == "bool":
                    self.assertIs(type(default), bool)
                elif kind == "int":
                    self.assertIs(type(default), int)
                elif kind == "float":
                    self.assertIs(type(default), float)
                else:
                    self.assertIs(type(default), str)
                    self.assertLessEqual(len(default), settings.MAX_VALUE_CHARS)

    def test_only_secrets_are_immutable_and_secrets_are_never_persistable(self):
        for entry in REGISTRY:
            with self.subTest(name=entry["name"]):
                if entry["scope"] == "secret":
                    self.assertFalse(entry["persistable"])
                else:
                    self.assertTrue(entry["persistable"])

    def test_the_wave_switches_have_the_requested_defaults(self):
        by_name = {entry["name"]: entry for entry in REGISTRY}
        for name, default in WAVE_DEFAULTS.items():
            with self.subTest(name=name):
                self.assertIn(name, by_name)
                self.assertEqual(by_name[name]["default"], default)
                if name == "autonomy_mode":
                    expected_kind = "str"
                elif name in WAVE_INT_NAMES:
                    expected_kind = "int"
                else:
                    expected_kind = "bool"
                self.assertEqual(by_name[name]["kind"], expected_kind)
        self.assertFalse(by_name["harness_tools"]["default"])

    def test_multiuser_hardening_switch_is_registered_and_bounded(self):
        by_name = {entry["name"]: entry for entry in REGISTRY}
        self.assertIn("chat_rate_limit_per_min", by_name)
        entry = by_name["chat_rate_limit_per_min"]
        self.assertEqual(entry["env"], "HELIX_CHAT_RATE_LIMIT_PER_MIN")
        self.assertEqual(entry["kind"], "int")
        self.assertEqual(entry["default"], 30)
        self.assertEqual(entry["scope"], "feature")
        self.assertTrue(entry["persistable"])
        self.assertEqual(settings._BOUNDS["chat_rate_limit_per_min"], (1, 600))

    def test_the_registry_holds_at_least_the_known_minimum(self):
        # 30 switches read by qwen_learning code at the time of writing, plus
        # HELIX_SUDO_PASS (scripts), plus the eight wave-2 switches.
        self.assertGreaterEqual(len(REGISTRY), 38)
        self.assertEqual(len(settings.registry()), len(REGISTRY))

    def test_registry_returns_fresh_copies(self):
        copies = registry()
        self.assertEqual(len(copies), len(REGISTRY))
        self.assertIsNot(copies[0], REGISTRY[0])
        copies[0]["default"] = "tampered"
        self.assertNotEqual(REGISTRY[0]["default"], "tampered")
        self.assertNotEqual(registry()[0]["default"], "tampered")

    def test_every_helix_token_in_the_code_is_registered(self):
        # Exclude the registry module itself: it necessarily names every env
        # verbatim, so including it would make the scan tautological.
        found = {}
        for path in sorted((REPO_ROOT / "qwen_learning").glob("*.py")):
            if path.name == "settings.py":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for token in HELIX_TOKEN.findall(text):
                found.setdefault(token, set()).add(path.name)
        registered = {entry["env"] for entry in REGISTRY}
        missing = {token: sorted(paths) for token, paths in found.items()
                   if token not in registered}
        self.assertEqual(missing, {},
                         "unregistered HELIX_ switches read by code: "
                         + repr(missing))
        self.assertGreaterEqual(len(found), 30)

    def test_every_helix_token_in_scripts_and_units_is_registered(self):
        files = []
        for base in (REPO_ROOT / "scripts", REPO_ROOT / "deploy"):
            if base.is_dir():
                files.extend(sorted(path for path in base.iterdir()
                                    if path.is_file()
                                    and path.suffix.lower() in STATE_SUFFIXES))
        for unit in sorted(REPO_ROOT.glob("*.service")):
            files.append(unit)
        found = {}
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            for token in HELIX_TOKEN.findall(text):
                found.setdefault(token, set()).add(path.name)
        registered = {entry["env"] for entry in REGISTRY}
        missing = {token: sorted(paths) for token, paths in found.items()
                   if token not in registered}
        self.assertEqual(missing, {},
                         "unregistered HELIX_ switches in scripts/units: "
                         + repr(missing))

    def test_float_kind_is_supported_by_the_coercion_layer(self):
        entry = {"name": "demo_float", "kind": "float"}
        self.assertEqual(settings._coerce_value(entry, "1.5"), 1.5)
        self.assertEqual(settings._coerce_value(entry, 2), 2.0)
        for bad in ("nan", "inf", "-inf", "x", None, [], True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    settings._coerce_value(entry, bad)

    def test_the_fixed_api_exists(self):
        for name in ("enabled", "get", "set", "reset", "toggle",
                     "list_settings", "summary", "health", "apply_to_environ",
                     "registry"):
            with self.subTest(name=name):
                self.assertTrue(callable(getattr(settings, name)))


# ---------------------------------------------------------------------------
# override > environment > default
# ---------------------------------------------------------------------------
class ResolutionTests(SettingsCase):
    def test_default_when_nothing_is_set(self):
        rows = {row["name"]: row for row in list_settings(self.root)}
        self.assertEqual(len(rows), len(REGISTRY))
        for entry in REGISTRY:
            row = rows[entry["name"]]
            if entry["scope"] == "secret":
                self.assertEqual(row["value"], "unset")
                self.assertEqual(row["source"], "default")
            else:
                self.assertEqual(row["value"], entry["default"])
                self.assertEqual(row["source"], "default")
                self.assertEqual(get(entry["name"], self.root), entry["default"])

    def test_environment_beats_default(self):
        os.environ["HELIX_COMPANY_MODE"] = "off"
        self.assertIs(enabled("company_mode", self.root), False)
        self.assertIs(get("company_mode", self.root), False)
        row = next(row for row in list_settings(self.root)
                   if row["name"] == "company_mode")
        self.assertEqual(row["source"], "env")
        self.assertIs(row["value"], False)

    def test_boolean_environment_values_coerce(self):
        for text, expected in (("on", True), ("ON", True), ("true", True),
                               ("1", True), ("off", False), ("False", False),
                               ("0", False)):
            with self.subTest(text=text):
                os.environ["HELIX_TOOL_POLICY"] = text
                self.assertIs(get("tool_policy", self.root), expected)
                self.assertIs(enabled("tool_policy", self.root), expected)

    def test_unparseable_environment_value_falls_back_to_the_default(self):
        os.environ["HELIX_AUTONOMY_CYCLES"] = "garbage"
        os.environ["HELIX_AUTONOMY_MODE"] = "bogus"
        os.environ["HELIX_COMPANY_MODE"] = "maybe"
        self.assertEqual(get("autonomy_cycles", self.root), 0)
        self.assertEqual(get("autonomy_mode", self.root), "full")
        self.assertIs(get("company_mode", self.root), True)
        self.assertEqual(
            next(row for row in list_settings(self.root)
                 if row["name"] == "autonomy_cycles")["source"], "default")

    def test_operator_shell_switches_resolve_by_environment(self):
        self.assertEqual(get("llama_port", self.root), 8091)
        self.assertEqual(get("model_alias", self.root), "qwen4-35b-a3b")
        os.environ["HELIX_LLAMA_PORT"] = "8123"
        os.environ["HELIX_MODEL_ALIAS"] = "alias-y"
        self.assertEqual(get("llama_port", self.root), 8123)
        self.assertEqual(get("model_alias", self.root), "alias-y")
        os.environ["HELIX_LLAMA_PORT"] = "garbage"
        self.assertEqual(get("llama_port", self.root), 8091)

    def test_state_override_beats_environment(self):
        os.environ["HELIX_COMPANY_MODE"] = "off"
        set_setting("company_mode", "on", self.root)
        self.assertIs(get("company_mode", self.root), True)
        self.assertEqual(
            next(row for row in list_settings(self.root)
                 if row["name"] == "company_mode")["source"], "override")
        reset("company_mode", self.root)
        self.assertIs(get("company_mode", self.root), False)  # env again

    def test_override_only_affects_its_own_setting(self):
        set_setting("company_mode", "off", self.root)
        self.assertEqual(get("autonomy_mode", self.root), "full")
        self.assertIs(get("tool_policy", self.root), True)

    def test_secrets_are_redacted_and_read_from_the_environment(self):
        os.environ["HELIX_WALLET_WIF"] = "cV-SECRET-WIF-VALUE"
        os.environ["HELIX_SUDO_PASS"] = "SECRET-SUDO-VALUE"
        self.assertEqual(get("wallet_wif", self.root), "set")
        self.assertEqual(get("sudo_pass", self.root), "set")
        self.assertIs(enabled("wallet_wif", self.root), True)
        rows = list_settings(self.root)
        secret_rows = {row["name"]: row for row in rows
                       if row["scope"] == "secret"}
        self.assertEqual(secret_rows["wallet_wif"]["value"], "set")
        self.assertEqual(secret_rows["sudo_pass"]["value"], "set")
        for dump in (json.dumps(rows), json.dumps(summary(self.root))):
            self.assertNotIn("cV-SECRET-WIF-VALUE", dump)
            self.assertNotIn("SECRET-SUDO-VALUE", dump)

    def test_secret_is_unset_without_the_environment(self):
        self.assertEqual(get("wallet_wif", self.root), "unset")
        self.assertIs(enabled("wallet_wif", self.root), False)

    def test_unknown_names_raise_an_honest_value_error(self):
        for call in (lambda: get("nope", self.root),
                     lambda: enabled("nope", self.root),
                     lambda: get(123, self.root),
                     lambda: get("HELIX_NO_SUCH_THING", self.root)):
            with self.subTest(call=call):
                with self.assertRaises(ValueError):
                    call()

    def test_reads_never_create_the_settings_file(self):
        missing_root = Path(self.root) / "nested" / "state"
        self.assertEqual(len(list_settings(missing_root)), len(REGISTRY))
        self.assertEqual(get("company_mode", missing_root), True)
        self.assertFalse(missing_root.exists())

    def test_hostile_state_dirs_read_as_no_overrides(self):
        for bad in (123, object(), [], {"a": 1}, "bad\x00path"):
            with self.subTest(bad=type(bad).__name__):
                self.assertEqual(len(list_settings(bad)), len(REGISTRY))
                self.assertEqual(get("company_mode", bad), True)
                self.assertFalse(health(bad)["ok"])
                self.assertFalse(summary(bad)["ok"])


# ---------------------------------------------------------------------------
# mutations: validation, atomicity, kinds
# ---------------------------------------------------------------------------
class MutationTests(SettingsCase):
    def test_concurrent_changes_to_different_switches_all_persist(self):
        # POST /api/settings is lock-free, so two operator changes can land at
        # once; the read-modify-write must not drop any of them.
        import threading
        names = ["company_mode", "autonomy_enabled", "tool_policy",
                 "open_registration", "extensions", "multiuser"]
        barrier = threading.Barrier(len(names))

        def flip(name):
            barrier.wait()
            set_setting(name, False, self.root, actor="test")

        threads = [threading.Thread(target=flip, args=(name,)) for name in names]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        stored = json.loads(self.state_file().read_text(encoding="utf-8"))["overrides"]
        self.assertEqual(stored, {name: False for name in names})
        for name in names:
            self.assertIs(get(name, self.root), False)

    def test_concurrent_toggles_of_one_switch_settle_consistently(self):
        import threading
        set_setting("company_mode", False, self.root, actor="test")
        barrier = threading.Barrier(20)

        def toggle_once():
            barrier.wait()
            toggle("company_mode", self.root, actor="test")

        threads = [threading.Thread(target=toggle_once) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        # An even number of flips returns to the start; nothing is left corrupt,
        # and the stored file still parses to a single boolean value.
        self.assertIs(get("company_mode", self.root), False)
        stored = json.loads(self.state_file().read_text(encoding="utf-8"))["overrides"]
        self.assertIs(stored["company_mode"], False)

    def test_set_persists_atomically_and_reports_provenance(self):
        result = set_setting("autonomy_cycles", "7", self.root)
        self.assertEqual(result, {"name": "autonomy_cycles", "previous": 0,
                                  "value": 7, "source": "override",
                                  "changed": True})
        payload = json.loads(self.state_file().read_text(encoding="utf-8"))
        self.assertEqual(payload, {"version": 1,
                                   "overrides": {"autonomy_cycles": 7}})
        self.assertEqual(get("autonomy_cycles", self.root), 7)
        self.assertEqual(list(Path(self.root).glob(".settings.json.*.tmp")), [])

    def test_set_coerces_by_declared_kind(self):
        self.assertIs(set_setting("company_mode", "off", self.root)["value"], False)
        self.assertIs(set_setting("tool_policy", "1", self.root)["value"], True)
        self.assertIs(set_setting("extensions", 0, self.root)["value"], False)
        self.assertEqual(set_setting("autonomy_cycles", " 12 ", self.root)["value"], 12)
        self.assertEqual(set_setting("autonomy_mode", "menu", self.root)["value"],
                         "menu")
        self.assertEqual(
            set_setting("memory_embeddings_model", "  model-x  ", self.root)["value"],
            "model-x")

    def test_set_refuses_kind_mismatches(self):
        cases = (("company_mode", "maybe"), ("autonomy_cycles", "abc"),
                 ("autonomy_cycles", "3.5"), ("autonomy_cycles", True),
                 ("autonomy_mode", 5), ("memory_embeddings_model", 5),
                 ("memory_embeddings_model", "a\x00b"),
                 ("memory_embeddings_model", "x" * 2001))
        for name, value in cases:
            with self.subTest(name=name, value=repr(value)):
                with self.assertRaises(ValueError):
                    set_setting(name, value, self.root)
        self.assertFalse(self.state_file().exists())

    def test_set_refuses_out_of_bounds_and_unknown_choices(self):
        cases = (("autonomy_cycles", -1), ("autonomy_sleep", 5),
                 ("rate_limit_per_min", -1), ("wallet_max_satoshis", 0),
                 ("memory_embeddings_dimensions", 0),
                 ("company_worker_rounds", 0), ("company_worker_rounds", 13),
                 ("company_worker_sleep", 4), ("company_worker_sleep", 3601),
                 ("company_worker_max_cycles", -1),
                 ("company_worker_max_cycles", 10001),
                 ("chat_rate_limit_per_min", 0),
                 ("chat_rate_limit_per_min", 601),
                 ("llama_port", 0), ("llama_port", 65536),
                 ("autonomy_mode", "bogus"), ("wallet_network", "signet"))
        for name, value in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    set_setting(name, value, self.root)
        self.assertFalse(self.state_file().exists())

    def test_set_refuses_unknown_and_secret_names(self):
        with self.assertRaises(ValueError):
            set_setting("no_such_setting", "on", self.root)
        for secret in ("wallet_wif", "sudo_pass"):
            with self.subTest(secret=secret):
                with self.assertRaises(ValueError) as raised:
                    set_setting(secret, "value", self.root)
                self.assertIn("secret", str(raised.exception))
        self.assertFalse(self.state_file().exists())
        self.assertEqual(self.audit_entries(), [])

    def test_repeated_set_reports_changed_honestly(self):
        first = set_setting("autonomy_cycles", 3, self.root)
        second = set_setting("autonomy_cycles", "3", self.root)
        third = set_setting("autonomy_cycles", 4, self.root)
        self.assertTrue(first["changed"])
        self.assertFalse(second["changed"])
        self.assertEqual(second["previous"], 3)
        self.assertTrue(third["changed"])
        self.assertEqual(third["previous"], 3)

    def test_reset_removes_the_override_and_restores_provenance(self):
        os.environ["HELIX_COMPANY_MODE"] = "off"
        set_setting("company_mode", "on", self.root)
        result = reset("company_mode", self.root)
        self.assertTrue(result["removed"])
        self.assertTrue(result["changed"])
        self.assertIs(result["previous"], True)
        self.assertIs(result["value"], False)
        self.assertEqual(result["source"], "env")
        payload = json.loads(self.state_file().read_text(encoding="utf-8"))
        self.assertEqual(payload["overrides"], {})
        self.assertIs(get("company_mode", self.root), False)

    def test_reset_of_an_absent_override_is_an_honest_noop(self):
        result = reset("company_mode", self.root)
        self.assertFalse(result["removed"])
        self.assertFalse(result["changed"])
        self.assertIs(result["value"], True)
        self.assertFalse(self.state_file().exists())
        self.assertEqual(self.audit_entries(), [])

    def test_reset_leaves_other_overrides_alone(self):
        set_setting("company_mode", "off", self.root)
        set_setting("autonomy_cycles", 9, self.root)
        reset("company_mode", self.root)
        self.assertIs(get("company_mode", self.root), True)
        self.assertEqual(get("autonomy_cycles", self.root), 9)

    def test_toggle_flips_a_boolean_and_refuses_other_kinds(self):
        first = toggle("company_mode", self.root)
        self.assertTrue(first["toggled"])
        self.assertIs(first["previous"], True)
        self.assertIs(first["value"], False)
        self.assertIs(enabled("company_mode", self.root), False)
        second = toggle("company_mode", self.root)
        self.assertIs(second["value"], True)
        with self.assertRaises(ValueError):
            toggle("autonomy_cycles", self.root)

    def test_company_worker_switches_resolve_and_persist(self):
        # Environment fallback first, then the persisted override wins.
        os.environ["HELIX_COMPANY_WORKERS"] = "off"
        os.environ["HELIX_COMPANY_WORKER_ROUNDS"] = "7"
        self.assertIs(enabled("company_workers", self.root), False)
        self.assertEqual(get("company_worker_rounds", self.root), 7)
        self.assertEqual(get("company_worker_sleep", self.root), 30)
        self.assertEqual(get("company_worker_max_cycles", self.root), 0)
        set_setting("company_workers", "on", self.root)
        set_setting("company_worker_rounds", 9, self.root)
        set_setting("company_worker_sleep", 45, self.root)
        set_setting("company_worker_max_cycles", 12, self.root)
        self.assertIs(enabled("company_workers", self.root), True)
        self.assertEqual(get("company_worker_rounds", self.root), 9)
        self.assertEqual(get("company_worker_sleep", self.root), 45)
        self.assertEqual(get("company_worker_max_cycles", self.root), 12)
        payload = json.loads(self.state_file().read_text(encoding="utf-8"))
        self.assertEqual(payload["overrides"],
                         {"company_workers": True,
                          "company_worker_rounds": 9,
                          "company_worker_sleep": 45,
                          "company_worker_max_cycles": 12})
        reset("company_workers", self.root)
        reset("company_worker_rounds", self.root)
        self.assertIs(enabled("company_workers", self.root), False)  # env again
        self.assertEqual(get("company_worker_rounds", self.root), 7)
        # The documented bounds are exactly enforced at the edges.
        for name, low, high in (("company_worker_rounds", 1, 12),
                                ("company_worker_sleep", 5, 3600),
                                ("company_worker_max_cycles", 0, 10000)):
            with self.subTest(name=name):
                set_setting(name, low, self.root)
                self.assertEqual(get(name, self.root), low)
                set_setting(name, high, self.root)
                self.assertEqual(get(name, self.root), high)

    def test_chat_rate_limit_switch_resolves_bounds_and_persists(self):
        self.assertEqual(get("chat_rate_limit_per_min", self.root), 30)
        os.environ["HELIX_CHAT_RATE_LIMIT_PER_MIN"] = "12"
        self.assertEqual(get("chat_rate_limit_per_min", self.root), 12)
        set_setting("chat_rate_limit_per_min", 7, self.root)
        self.assertEqual(get("chat_rate_limit_per_min", self.root), 7)
        reset("chat_rate_limit_per_min", self.root)
        self.assertEqual(get("chat_rate_limit_per_min", self.root), 12)
        os.environ.pop("HELIX_CHAT_RATE_LIMIT_PER_MIN", None)
        for low, high in ((1, 600),):
            for value in (low, high):
                set_setting("chat_rate_limit_per_min", value, self.root)
                self.assertEqual(get("chat_rate_limit_per_min", self.root), value)
        for bad in (0, 601, -1, "1.5", True, "abc"):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    set_setting("chat_rate_limit_per_min", bad, self.root)
        payload = json.loads(self.state_file().read_text(encoding="utf-8"))
        self.assertEqual(payload["overrides"]["chat_rate_limit_per_min"], 600)

    def test_omni_planner_switch_defaults_off_and_persists(self):
        self.assertIs(get("omni_planner", self.root), False)
        self.assertIs(enabled("omni_planner", self.root), False)
        os.environ["HELIX_OMNI_PLANNER"] = "on"
        self.assertIs(get("omni_planner", self.root), True)
        self.assertIs(enabled("omni_planner", self.root), True)
        set_setting("omni_planner", "off", self.root)
        self.assertIs(get("omni_planner", self.root), False)
        self.assertEqual(os.environ["HELIX_OMNI_PLANNER"], "off")
        flipped = toggle("omni_planner", self.root)
        self.assertIs(flipped["value"], True)
        self.assertEqual(os.environ["HELIX_OMNI_PLANNER"], "on")
        payload = json.loads(self.state_file().read_text(encoding="utf-8"))
        self.assertIs(payload["overrides"]["omni_planner"], True)
        reset("omni_planner", self.root)
        self.assertIs(get("omni_planner", self.root), True)  # env restored
        os.environ.pop("HELIX_OMNI_PLANNER", None)
        self.assertIs(get("omni_planner", self.root), False)

    def test_chat_max_tokens_defaults_uncapped_and_accepts_4m_bound(self):
        self.assertEqual(get("chat_max_tokens", self.root), 0)
        set_setting("chat_max_tokens", 1_048_576, self.root)
        self.assertEqual(get("chat_max_tokens", self.root), 1_048_576)
        set_setting("chat_max_tokens", 4_194_304, self.root)
        self.assertEqual(get("chat_max_tokens", self.root), 4_194_304)
        with self.assertRaises(ValueError):
            set_setting("chat_max_tokens", 4_194_305, self.root)
        set_setting("chat_max_tokens", 0, self.root)
        self.assertEqual(get("chat_max_tokens", self.root), 0)

    def test_set_into_a_missing_state_dir_creates_it(self):
        nested = Path(self.root) / "nested" / "state"
        set_setting("company_mode", "off", nested)
        self.assertTrue((nested / "settings.json").is_file())
        self.assertIs(get("company_mode", nested), False)

    def test_atomic_write_failure_leaves_the_old_file_and_the_audit_intact(self):
        set_setting("company_mode", "off", self.root)
        before = self.state_file().read_bytes()
        audit_before = len(self.audit_entries())
        with mock.patch.object(settings.os, "replace",
                               side_effect=OSError("disk full")):
            with self.assertRaises(ValueError):
                set_setting("autonomy_cycles", 5, self.root)
        self.assertEqual(self.state_file().read_bytes(), before)
        self.assertEqual(len(self.audit_entries()), audit_before)
        self.assertEqual(list(Path(self.root).glob(".settings.json.*.tmp")), [])


# ---------------------------------------------------------------------------
# corrupt, forged, oversized state: honest reads, refusing writes
# ---------------------------------------------------------------------------
class CorruptionTests(SettingsCase):
    def test_corrupt_json_reads_as_no_overrides_and_is_not_overwritten(self):
        self.write_state("{not json at all")
        self.assertIs(get("company_mode", self.root), True)
        rows = list_settings(self.root)
        self.assertTrue(all(row["source"] == "default" for row in rows))
        report = health(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["file"]["status"], "unreadable")
        self.assertEqual(report["file"]["reason"], "invalid_json")
        self.assertFalse(summary(self.root)["ok"])
        with self.assertRaises(ValueError) as raised:
            set_setting("company_mode", "off", self.root)
        self.assertIn("refusing to overwrite", str(raised.exception))
        self.assertEqual(self.state_file().read_text(encoding="utf-8"),
                         "{not json at all")
        self.assertEqual(self.audit_entries(), [])

    def test_oversized_file_is_refused_on_read_and_write(self):
        payload = json.dumps({"version": 1, "overrides": {},
                              "padding": "x" * settings.MAX_JSON_BYTES})
        self.assertGreater(len(payload.encode("utf-8")),
                           settings.MAX_JSON_BYTES)
        self.write_state(payload)
        report = health(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["file"]["status"], "unreadable")
        self.assertTrue(report["file"]["reason"].startswith("oversized"))
        self.assertIs(get("company_mode", self.root), True)
        with self.assertRaises(ValueError):
            set_setting("company_mode", "off", self.root)
        with self.assertRaises(ValueError):
            reset("company_mode", self.root)

    def test_wrong_version_and_invalid_shapes_are_unreadable(self):
        for payload in ({"version": 99, "overrides": {"company_mode": False}},
                        {"overrides": {"company_mode": False}},
                        {"version": 1, "overrides": []},
                        {"version": 1, "overrides": None}):
            with self.subTest(payload=payload):
                self.write_state(payload)
                report = health(self.root)
                self.assertEqual(report["file"]["status"], "unreadable")
                self.assertEqual(report["file"]["reason"], "invalid_shape")
                self.assertIs(get("company_mode", self.root), True)
                with self.assertRaises(ValueError):
                    set_setting("autonomy_cycles", 1, self.root)

    def test_invalid_override_entries_are_reported_and_never_clobbered(self):
        self.write_overrides({"company_mode": "maybe", "nope": True,
                              "wallet_wif": "SECRET"})
        report = health(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["file"]["invalid_overrides"], 3)
        self.assertEqual(report["file"]["valid_overrides"], 0)
        self.assertEqual(len(report["file"]["invalid_names"]), 3)
        self.assertFalse(summary(self.root)["ok"])
        self.assertIs(get("company_mode", self.root), True)
        before = self.state_file().read_text(encoding="utf-8")
        with self.assertRaises(ValueError) as raised:
            set_setting("autonomy_cycles", 5, self.root)
        self.assertIn("refusing to overwrite", str(raised.exception))
        self.assertEqual(self.state_file().read_text(encoding="utf-8"), before)

    def test_valid_entries_survive_a_neighbouring_invalid_entry(self):
        self.write_overrides({"company_mode": False, "nope": True})
        self.assertIs(get("company_mode", self.root), False)
        report = health(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["file"]["valid_overrides"], 1)
        self.assertEqual(report["file"]["invalid_overrides"], 1)

    def test_unknown_future_keys_are_carried_through_on_write_for_rollback_safety(self):
        future = {
            "future_flag": True,
            "future_limit": 42,
            "future_ratio": 0.5,
            "future_mode": "auto",
        }
        self.write_overrides({"company_mode": False, **future})
        report = health(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["file"]["valid_overrides"], 1)
        self.assertEqual(report["file"]["invalid_overrides"], len(future))

        set_setting("autonomy_cycles", 5, self.root)
        payload = json.loads(self.state_file().read_text(encoding="utf-8"))
        self.assertEqual(payload["overrides"],
                         {"autonomy_cycles": 5, "company_mode": False, **future})

        toggle("company_mode", self.root)
        payload = json.loads(self.state_file().read_text(encoding="utf-8"))
        self.assertEqual(payload["overrides"],
                         {"autonomy_cycles": 5, "company_mode": True, **future})

        reset("company_mode", self.root)
        payload = json.loads(self.state_file().read_text(encoding="utf-8"))
        self.assertEqual(payload["overrides"],
                         {"autonomy_cycles": 5, **future})

        with self.assertRaises(ValueError):
            set_setting("future_flag", False, self.root)
        with self.assertRaises(ValueError):
            reset("future_flag", self.root)
        self.assertNotIn("HELIX_FUTURE_FLAG", os.environ)
        self.assertEqual(apply_to_environ(self.root), ["autonomy_cycles"])
        self.assertNotIn("HELIX_FUTURE_FLAG", os.environ)

    def test_malformed_unknown_keys_and_known_invalid_entries_still_refuse_write(self):
        cases = (
            json.dumps({"version": 1, "overrides": {"future_obj": {"nested": 1}}}),
            json.dumps({"version": 1, "overrides": {"future_list": [1, 2]}}),
            json.dumps({"version": 1, "overrides": {"future_none": None}}),
            json.dumps({"version": 1, "overrides": {"": True}}),
            json.dumps({"version": 1, "overrides": {"bad\x00key": True}}),
            json.dumps({"version": 1, "overrides": {"future_str": "a\x00b"}}),
            json.dumps({"version": 1, "overrides": {
                "future_str": "x" * (settings.MAX_VALUE_CHARS + 1)}}),
            '{"version":1,"overrides":{"future_nan":NaN}}',
            json.dumps({"version": 1, "overrides": {
                "future_flag": True, "company_mode": "maybe"}}),
            json.dumps({"version": 1, "overrides": {
                "future_flag": True, "wallet_wif": "SECRET"}}),
        )
        for raw in cases:
            with self.subTest(raw=raw[:80]):
                self.write_state(raw)
                with self.assertRaises(ValueError) as raised:
                    set_setting("autonomy_cycles", 5, self.root)
                self.assertIn("refusing to overwrite", str(raised.exception))
                self.assertEqual(self.state_file().read_text(encoding="utf-8"), raw)

    def test_missing_file_is_normal(self):
        report = health(self.root)
        self.assertTrue(report["ok"])
        self.assertEqual(report["file"]["status"], "missing")
        self.assertIsNone(report["file"]["reason"])
        self.assertEqual(report["counts"]["overrides"], 0)

    def test_empty_override_document_is_valid(self):
        self.write_overrides({})
        self.assertTrue(health(self.root)["ok"])
        set_setting("company_mode", "off", self.root)
        self.assertIs(get("company_mode", self.root), False)

    def test_state_dir_that_is_a_plain_file_never_raises_on_read(self):
        path = Path(self.root) / "not-a-dir"
        path.write_text("x", encoding="utf-8")
        self.assertEqual(len(list_settings(path)), len(REGISTRY))
        self.assertFalse(health(path)["ok"])
        with self.assertRaises(ValueError):
            set_setting("company_mode", "off", path)

    def test_settings_json_as_a_directory_is_refused_on_write(self):
        (Path(self.root) / "settings.json").mkdir()
        self.assertIs(get("company_mode", self.root), True)
        with self.assertRaises(ValueError):
            set_setting("company_mode", "off", self.root)


# ---------------------------------------------------------------------------
# audit events (never secrets)
# ---------------------------------------------------------------------------
class AuditTests(SettingsCase):
    def test_set_appends_a_setting_changed_event(self):
        set_setting("company_mode", "off", self.root, actor="tester")
        entries = self.audit_entries()
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["event"], "setting_changed")
        self.assertEqual(entry["detail"], {
            "name": "company_mode", "previous": True, "value": False,
            "actor": "tester", "changed": True})

    def test_toggle_and_reset_append_events_in_order(self):
        toggle("company_mode", self.root, actor="tester")
        reset("company_mode", self.root, actor="tester")
        events = [entry["event"] for entry in self.audit_entries()]
        self.assertEqual(events, ["setting_changed", "setting_reset"])
        reset_detail = self.audit_entries()[-1]["detail"]
        self.assertEqual(reset_detail["name"], "company_mode")
        self.assertEqual(reset_detail["actor"], "tester")

    def test_refused_mutations_write_no_audit(self):
        for call in (lambda: set_setting("wallet_wif", "x", self.root),
                     lambda: set_setting("no_such", "x", self.root),
                     lambda: set_setting("company_mode", "maybe", self.root),
                     lambda: toggle("autonomy_cycles", self.root)):
            with self.subTest(call=call):
                with self.assertRaises(ValueError):
                    call()
        self.assertEqual(self.audit_entries(), [])

    def test_a_broken_audit_trail_never_breaks_a_mutation(self):
        with mock.patch("qwen_learning.audit.append_audit",
                        side_effect=RuntimeError("audit down")):
            result = set_setting("company_mode", "off", self.root)
        self.assertIs(result["value"], False)
        self.assertIs(get("company_mode", self.root), False)

    def test_the_audit_trail_never_contains_a_secret(self):
        os.environ["HELIX_WALLET_WIF"] = "AUDIT-SECRET-WIF"
        os.environ["HELIX_SUDO_PASS"] = "AUDIT-SECRET-SUDO"
        set_setting("company_mode", "off", self.root)
        audit_text = (Path(self.root) / "policy-audit.jsonl").read_text(
            encoding="utf-8")
        self.assertNotIn("AUDIT-SECRET-WIF", audit_text)
        self.assertNotIn("AUDIT-SECRET-SUDO", audit_text)


# ---------------------------------------------------------------------------
# the environment bridge
# ---------------------------------------------------------------------------
class EnvironmentBridgeTests(SettingsCase):
    def test_apply_writes_persisted_overrides_as_environment_values(self):
        self.write_overrides({"company_mode": False, "autonomy_cycles": 7,
                              "autonomy_sleep": 90, "autonomy_mode": "menu"})
        applied = apply_to_environ(self.root)
        self.assertEqual(sorted(applied), ["autonomy_cycles", "autonomy_mode",
                                           "autonomy_sleep", "company_mode"])
        self.assertEqual(os.environ["HELIX_COMPANY_MODE"], "off")
        self.assertEqual(os.environ["HELIX_AUTONOMY_CYCLES"], "7")
        self.assertEqual(os.environ["HELIX_AUTONOMY_SLEEP"], "90")
        self.assertEqual(os.environ["HELIX_AUTONOMY_MODE"], "menu")

    def test_apply_is_idempotent(self):
        self.write_overrides({"company_mode": False})
        first = apply_to_environ(self.root)
        second = apply_to_environ(self.root)
        self.assertEqual(first, ["company_mode"])
        self.assertEqual(second, ["company_mode"])
        self.assertEqual(os.environ["HELIX_COMPANY_MODE"], "off")

    def test_apply_never_touches_a_secret(self):
        os.environ["HELIX_WALLET_WIF"] = "BRIDGE-SECRET-WIF"
        os.environ["HELIX_SUDO_PASS"] = "BRIDGE-SECRET-SUDO"
        self.write_overrides({"company_mode": True})
        applied = apply_to_environ(self.root)
        self.assertEqual(applied, ["company_mode"])
        self.assertEqual(os.environ["HELIX_WALLET_WIF"], "BRIDGE-SECRET-WIF")
        self.assertEqual(os.environ["HELIX_SUDO_PASS"], "BRIDGE-SECRET-SUDO")

    def test_presence_read_gates_remove_the_variable_when_turned_off(self):
        os.environ["HELIX_HARNESS_TOOLS"] = "on"
        self.write_overrides({"harness_tools": False})
        apply_to_environ(self.root)
        self.assertNotIn("HELIX_HARNESS_TOOLS", os.environ)
        self.write_overrides({"harness_tools": True})
        apply_to_environ(self.root)
        self.assertEqual(os.environ["HELIX_HARNESS_TOOLS"], "on")

    def test_apply_does_not_claim_defaults_or_untouched_variables(self):
        os.environ["HELIX_TOOL_POLICY"] = "env-value"
        self.write_overrides({"company_mode": False})
        applied = apply_to_environ(self.root)
        self.assertEqual(applied, ["company_mode"])
        self.assertEqual(os.environ["HELIX_TOOL_POLICY"], "env-value")

    def test_corrupt_state_applies_nothing_and_never_raises(self):
        self.write_state("garbage")
        self.assertEqual(apply_to_environ(self.root), [])
        self.assertEqual(
            [key for key in os.environ if key.startswith("HELIX_")], [])
        self.assertEqual(apply_to_environ(object()), [])

    def test_reset_restores_the_pre_override_environment_value(self):
        os.environ["HELIX_COMPANY_MODE"] = "on"
        set_setting("company_mode", "off", self.root)
        self.assertEqual(os.environ["HELIX_COMPANY_MODE"], "off")
        reset("company_mode", self.root)
        self.assertEqual(os.environ["HELIX_COMPANY_MODE"], "on")

    def test_reset_removes_a_variable_that_was_absent_before(self):
        set_setting("company_mode", "off", self.root)
        self.assertEqual(os.environ["HELIX_COMPANY_MODE"], "off")
        reset("company_mode", self.root)
        self.assertNotIn("HELIX_COMPANY_MODE", os.environ)

    def test_a_live_set_reaches_the_effective_environment_immediately(self):
        set_setting("tool_policy", "off", self.root)
        self.assertEqual(os.environ["HELIX_TOOL_POLICY"], "off")
        toggle("tool_policy", self.root)
        self.assertEqual(os.environ["HELIX_TOOL_POLICY"], "on")


# ---------------------------------------------------------------------------
# JSON-safe operator views
# ---------------------------------------------------------------------------
class SummaryShapeTests(SettingsCase):
    def test_list_settings_rows_are_json_safe_and_complete(self):
        rows = list_settings(self.root)
        json.dumps(rows, allow_nan=False)
        self.assertEqual(len(rows), len(REGISTRY))
        for row in rows:
            with self.subTest(name=row["name"]):
                self.assertEqual(set(row), ROW_KEYS)
                self.assertIn(row["source"], ("override", "env", "default"))
        names = [row["name"] for row in rows]
        self.assertEqual(names, [entry["name"] for entry in REGISTRY])

    def test_summary_shape_is_json_safe(self):
        set_setting("company_mode", "off", self.root)
        report = summary(self.root)
        json.dumps(report, allow_nan=False)
        self.assertEqual(set(report),
                         {"version", "state_dir", "ok", "file", "counts",
                          "settings"})
        self.assertTrue(report["ok"])
        self.assertEqual(report["version"], settings.VERSION)
        self.assertEqual(report["file"]["overrides"], 1)
        self.assertEqual(report["file"]["status"], "ok")
        counts = report["counts"]
        self.assertEqual(counts["total"], len(REGISTRY))
        self.assertEqual(counts["override"], 1)
        self.assertEqual(counts["override"] + counts["env"] + counts["default"],
                         counts["total"])
        self.assertEqual(sum(1 for row in report["settings"]
                             if row["scope"] == "secret"), counts["secrets"])
        self.assertEqual(len(report["settings"]), len(REGISTRY))

    def test_summary_reports_corruption_honestly(self):
        self.write_state("{broken")
        report = summary(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["file"]["status"], "unreadable")
        self.assertEqual(report["file"]["reason"], "invalid_json")
        self.assertEqual(report["counts"]["override"], 0)
        json.dumps(report, allow_nan=False)

    def test_secret_markers_are_the_only_secret_surface(self):
        os.environ["HELIX_WALLET_WIF"] = "SURFACE-SECRET-WIF"
        rows = {row["name"]: row for row in list_settings(self.root)}
        self.assertEqual(rows["wallet_wif"]["value"], "set")
        self.assertEqual(rows["wallet_wif"]["default"], "")
        self.assertNotIn("SURFACE-SECRET-WIF", json.dumps(rows))
        self.assertNotIn("SURFACE-SECRET-WIF", json.dumps(summary(self.root)))


# ---------------------------------------------------------------------------
# the operator CLI
# ---------------------------------------------------------------------------
class CliTests(SettingsCase):
    def test_parser_accepts_the_settings_subcommands(self):
        from qwen_learning.__main__ import build_parser
        parser = build_parser()
        parsed = parser.parse_args(["--state", "s", "settings", "list"])
        self.assertEqual((parsed.command, parsed.settings_op, parsed.state),
                         ("settings", "list", "s"))
        parsed = parser.parse_args(["settings", "set", "company_mode", "off"])
        self.assertEqual((parsed.name, parsed.value), ("company_mode", "off"))
        self.assertEqual(parser.parse_args(["settings", "reset", "tool_policy"]).name,
                         "tool_policy")
        self.assertEqual(parser.parse_args(["settings", "toggle", "multiuser"]).name,
                         "multiuser")
        with self.assertRaises(SystemExit):
            parser.parse_args(["settings"])

    def test_settings_command_helper_routes_every_operation(self):
        from qwen_learning.__main__ import settings_command
        listed = settings_command(self.root, "list")
        self.assertEqual(len(listed), len(REGISTRY))
        changed = settings_command(self.root, "set", "company_mode", "off")
        self.assertIs(changed["value"], False)
        flipped = settings_command(self.root, "toggle", "company_mode")
        self.assertIs(flipped["value"], True)
        removed = settings_command(self.root, "reset", "company_mode")
        self.assertTrue(removed["removed"])
        with self.assertRaises(ValueError):
            settings_command(self.root, "explode")

    def test_main_dispatches_settings_commands_as_json(self):
        from qwen_learning.__main__ import main
        argv = ["qwen_learning", "--state", self.root, "settings", "set",
                "autonomy_cycles", "5"]
        with mock.patch.object(sys, "argv", argv):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main()
        result = json.loads(captured.getvalue())
        self.assertEqual(result["value"], 5)
        self.assertTrue(result["changed"])

        with mock.patch.object(sys, "argv",
                               ["qwen_learning", "--state", self.root,
                                "settings", "list"]):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main()
        rows = json.loads(captured.getvalue())
        self.assertEqual(len(rows), len(REGISTRY))
        self.assertEqual(next(row for row in rows
                              if row["name"] == "autonomy_cycles")["source"],
                         "override")

    def test_main_reports_an_invalid_setting_as_honest_json(self):
        from qwen_learning.__main__ import main
        with mock.patch.object(sys, "argv",
                               ["qwen_learning", "--state", self.root,
                                "settings", "set", "no_such_setting", "on"]):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                with self.assertRaises(SystemExit) as raised:
                    main()
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("unknown setting", json.loads(captured.getvalue())["error"])

    def test_main_applies_persisted_overrides_before_dispatch(self):
        from qwen_learning.__main__ import main
        self.write_overrides({"company_mode": False})
        with mock.patch.object(sys, "argv",
                               ["qwen_learning", "--state", self.root,
                                "settings", "list"]):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main()
        rows = json.loads(captured.getvalue())
        self.assertEqual(os.environ["HELIX_COMPANY_MODE"], "off")
        self.assertEqual(next(row for row in rows
                              if row["name"] == "company_mode")["source"],
                         "override")

    def test_main_survives_a_corrupt_settings_file(self):
        from qwen_learning.__main__ import main
        self.write_state("{broken")
        with mock.patch.object(sys, "argv",
                               ["qwen_learning", "--state", self.root,
                                "settings", "list"]):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main()
        rows = json.loads(captured.getvalue())
        self.assertEqual(len(rows), len(REGISTRY))
        self.assertEqual(next(row for row in rows
                              if row["name"] == "company_mode")["source"],
                         "default")


# ---------------------------------------------------------------------------
# the documentation speaks for the same registry
# ---------------------------------------------------------------------------
class DocumentationTests(unittest.TestCase):
    def test_settings_doc_mentions_every_registered_switch(self):
        path = REPO_ROOT / "docs" / "SETTINGS.md"
        self.assertTrue(path.is_file(), "docs/SETTINGS.md is missing")
        text = path.read_text(encoding="utf-8")
        for entry in REGISTRY:
            with self.subTest(name=entry["name"]):
                self.assertIn(entry["env"], text)
                self.assertIn(entry["name"], text)
        for phrase in ("override > environment > registry default",
                       "secrets", "setting_changed", "setting_reset",
                       "restart"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, text)


if __name__ == "__main__":
    unittest.main()
