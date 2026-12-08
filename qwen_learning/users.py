"""Local username/password accounts and per-user saved chats.

This is attribution, not internet authentication. The serve session token
still gates the transport (the served UI embeds it and every API call carries
it); these accounts only decide which local person a request belongs to and
where their saved chats live. The default bind is loopback, so the threat
model is "other people at this machine", not "strangers on the network".

Passwords are PBKDF2-HMAC-SHA256 with a per-account 16-byte random salt and
240,000 iterations, stored as pbkdf2_sha256$iterations$salt_hex$hash_hex.
Plaintext is never stored, logged or audited. Session tokens are opaque
secrets.token_urlsafe(32) values; only their sha256 hex digest is stored,
with a user and an expiry. Accounts live in state/users.json and sessions
in state/users-sessions.json; both are written atomically with mode 0600
where the filesystem supports it.

Saved chats are one bounded JSON file per chat under
state/users/<name>/chats/<chat_id>.json (mode 0600). user_chat_dir returns
state/users/<name>, which is also a valid state directory for
qwen_learning.commands (chat-context.json), so commands and the rolling
context work per user unchanged.

Reads are tolerant: a missing or corrupt file is an empty result plus a
diagnostic from health, never an exception. Mutations are strict: they
raise ValueError with a safe message rather than overwrite data they cannot
parse, and every account/chat management change appends one audit event
through qwen_learning.audit. The audit detail never contains a password,
password hash or session token.

Hardening: chat requests are limited per account (per remote address for the
legacy token identity) by a bounded in-process token bucket configured through
the central settings registry (chat_rate_limit_per_min, default 30, 1..600).
Sign-in success and failure are recorded in a capped, atomic, 0600 JSONL file
with the account name, time and remote address only - never a password, hash,
session token or chat content. login_audit() returns the newest-first events.

Honest limits: file mode 0600 is best effort on Windows; the last-operator
rule protects against lockout but this is still a local trust boundary, not
a secret store. The chat limiter and the login audit are both in-process and
bounded, not a distributed throttle or an indefinite history. The serve adds a
per-remote+name failed-login throttle (5 failures / 5 minutes, in-process) so
LAN brute force is slowed without persistent lockout state. See
docs/USERS.md.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

__all__ = [
    "configure_state_dir",
    "default_state_dir",
    "ensure_operator",
    "create_user",
    "delete_user",
    "change_password",
    "set_role",
    "list_users",
    "get_user",
    "get_user_by_session",
    "login",
    "normalize_email",
    "email_account",
    "account_email",
    "sign_in_with_email",
    "verify_session",
    "revoke_session",
    "revoke_user",
    "logout",
    "user_chat_dir",
    "append_turn",
    "new_chat",
    "list_chats",
    "get_chat",
    "delete_chat",
    "clear_chats",
    "multiuser_enabled",
    "health",
    "ChatRateLimiter",
    "chat_rate_limit_per_min",
    "enforce_chat_rate",
    "reset_chat_rate_limiter",
    "login_audit",
    "DEFAULT_CHAT_RATE_LIMIT_PER_MIN",
    "MAX_CHAT_RATE_LIMIT_PER_MIN",
    "MAX_LOGIN_AUDIT_LINES",
    "ROLES",
    "SESSION_TTL_SECONDS",
]

ROLES = ("operator", "member")
NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
CHAT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CHAT_ROLE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")

PBKDF2_ALGORITHM = "pbkdf2_sha256"
PBKDF2_ITERATIONS = 240_000
PBKDF2_MIN_ITERATIONS = 100_000
PBKDF2_MAX_ITERATIONS = 2_000_000
SALT_BYTES = 16
HASH_BYTES = 32
PASSWORD_MIN = 8
PASSWORD_MAX = 200          # the service login route enforces the same 8..200

SESSION_TTL_SECONDS = 43_200          # 12 hours
MAX_SESSIONS_PER_USER = 8
MAX_SESSIONS_GLOBAL = 64
TOKEN_MIN_CHARS = 20                   # token_urlsafe(32) is 43; reject junk early
TOKEN_MAX_CHARS = 128

MAX_USERS = 64
MAX_CHATS_PER_USER = 200
MAX_TURNS_PER_CHAT = 200
MAX_TURN_CHARS = 32_768
MAX_META_BYTES = 2_048
MAX_USER_STORE_BYTES = 16 * 1024 * 1024
TITLE_CHARS = 60

# Per-identity chat rate limiting: a bounded in-process token bucket.
DEFAULT_CHAT_RATE_LIMIT_PER_MIN = 30
MIN_CHAT_RATE_LIMIT_PER_MIN = 1
MAX_CHAT_RATE_LIMIT_PER_MIN = 600
MAX_RATE_LIMIT_KEYS = 512

# Bounded login audit (successes and failures; never credentials).
LOGIN_AUDIT_FILE = "users-login-audit.jsonl"
MAX_LOGIN_AUDIT_LINES = 1024
MAX_LOGIN_AUDIT_NAME_CHARS = 32
MAX_LOGIN_AUDIT_REMOTE_CHARS = 64

_LOCK = threading.RLock()
_DEFAULT_STATE_DIR = None


# ---------------------------------------------------------------------------
# state directory resolution
# ---------------------------------------------------------------------------

def configure_state_dir(state_dir):
    """Remember a default state directory for calls that omit one.

    The serve process should call this once with its workflow state dir (or
    just pass state_dir= explicitly). Without it the default is Path("state"),
    matching the CLI --state default. No environment variable is read here so
    the settings registry has one documented HELIX_* token to own
    (HELIX_MULTIUSER, see multiuser_enabled)."""
    global _DEFAULT_STATE_DIR
    _DEFAULT_STATE_DIR = Path(state_dir)


def default_state_dir():
    """The configured default state directory, else Path("state")."""
    if _DEFAULT_STATE_DIR is not None:
        return Path(_DEFAULT_STATE_DIR)
    return Path("state")


def _state(state_dir=None):
    return Path(state_dir) if state_dir is not None else default_state_dir()


def _users_path(state_dir):
    return _state(state_dir) / "users.json"


def _sessions_path(state_dir):
    return _state(state_dir) / "users-sessions.json"


def _users_root(state_dir):
    return _state(state_dir) / "users"


def user_chat_dir(state_dir, user):
    """state/users/<name>: a per-user state dir for chats and chat-context.json.

    Passing this directory to qwen_learning.commands.load_context/append_turn
    keeps the rolling context per user with no changes to commands.py. Creates
    the directory (0700 where the filesystem supports modes) and raises
    ValueError for an invalid name."""
    name = _require_name(user)
    path = _users_root(_state(state_dir)) / name
    path.mkdir(parents=True, exist_ok=True)
    _chmod(path, 0o700)
    return path


def _chats_dir(state_dir, user):
    return user_chat_dir(state_dir, user) / "chats"


# ---------------------------------------------------------------------------
# small, boring helpers: time, atomic writes, tolerant reads
# ---------------------------------------------------------------------------

def _now():
    return time.time()


def _atomic_write(path, text, mode=0o600):
    """Write text to path atomically: temp file in the same directory,
    fsync, chmod, then os.replace. A crash leaves the old file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".helix-", suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass  # fsync is a durability bonus, not a correctness requirement
        _chmod(temp_path, mode)
        os.replace(temp_path, path)
    except BaseException:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise


def _chmod(path, mode):
    try:
        os.chmod(path, mode)
    except OSError:
        pass  # Windows has no POSIX modes; permissions are best effort there


def _read_json(path):
    """JSON object at path, or None for missing/corrupt/not-an-object."""
    try:
        if not Path(path).is_file():
            return None
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _dump(payload):
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def _audit(state_dir, event, detail):
    """Best-effort policy-audit append; the trail never breaks auth."""
    try:
        from .audit import append_audit
        append_audit(state_dir, event, detail)
    except (ImportError, OSError, ValueError, TypeError):
        pass


def _safe_actor(actor):
    text = str(actor if actor is not None else "operator")[:64]
    cleaned = "".join(ch for ch in text if 32 <= ord(ch) < 127)
    return cleaned or "operator"


# ---------------------------------------------------------------------------
# passwords
# ---------------------------------------------------------------------------

def _hash_password(password, *, iterations=None, salt=None):
    """The stored form: pbkdf2_sha256$iterations$salt_hex$hash_hex."""
    iterations = PBKDF2_ITERATIONS if iterations is None else int(iterations)
    salt = secrets.token_bytes(SALT_BYTES) if salt is None else bytes(salt)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt,
                                 iterations, dklen=HASH_BYTES)
    return (PBKDF2_ALGORITHM + "$" + str(iterations) + "$"
            + salt.hex() + "$" + digest.hex())


def _verify_password(password, stored):
    """Constant-time check of a stored hash. False on any malformed input."""
    if not isinstance(stored, str) or not isinstance(password, str):
        return False
    parts = stored.split("$")
    if len(parts) != 4:
        return False
    algorithm, iterations_text, salt_hex, digest_hex = parts
    if algorithm != PBKDF2_ALGORITHM:
        return False
    try:
        iterations = int(iterations_text)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False
    if not PBKDF2_MIN_ITERATIONS <= iterations <= PBKDF2_MAX_ITERATIONS:
        return False
    if len(salt) < SALT_BYTES or len(expected) != HASH_BYTES:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt,
                                 iterations, dklen=HASH_BYTES)
    return hmac.compare_digest(actual, expected)


@lru_cache(maxsize=1)
def _burn_record():
    """One valid hash used to spend the same PBKDF2 work on unknown names,
    so a local observer cannot tell 'no such user' from 'wrong password' by
    timing. It guards no account: the salt is fixed and the password is
    empty, and it is never stored anywhere."""
    return _hash_password("", salt=b"\x00" * SALT_BYTES)


def _burn_password(password):
    _verify_password(password if isinstance(password, str) else "", _burn_record())


def _require_password(password):
    if not isinstance(password, str):
        raise ValueError("password must be text")
    if len(password) < PASSWORD_MIN:
        raise ValueError("password must be at least " + str(PASSWORD_MIN) + " characters")
    if len(password) > PASSWORD_MAX:
        raise ValueError("password must be at most " + str(PASSWORD_MAX) + " characters")
    if "\x00" in password:
        raise ValueError("password must not contain NUL characters")
    return password


# ---------------------------------------------------------------------------
# name and role validation
# ---------------------------------------------------------------------------

def _require_name(name):
    if not isinstance(name, str) or NAME_RE.fullmatch(name) is None:
        raise ValueError("user names are 2-32 characters: lowercase letters, digits, "
                         "underscore or dash, starting with a letter")
    return name


def _valid_name(name):
    return name if isinstance(name, str) and NAME_RE.fullmatch(name) else None


def _require_role(role):
    if role not in ROLES:
        raise ValueError("role must be one of: " + ", ".join(ROLES))
    return role


# ---------------------------------------------------------------------------
# account store: state/users.json
# ---------------------------------------------------------------------------

def _account_row(row):
    """A valid stored account dict, or None. Never mutates row."""
    if not isinstance(row, dict):
        return None
    if not _valid_name(row.get("name")):
        return None
    if row.get("role") not in ROLES:
        return None
    if not isinstance(row.get("password"), str):
        return None
    return row


def _tolerant_accounts(state_dir):
    """Valid account rows; corrupt or missing store -> []."""
    payload = _read_json(_users_path(state_dir))
    if payload is None or not isinstance(payload.get("users"), list):
        return []
    users = []
    seen = set()
    for row in payload["users"]:
        account = _account_row(row)
        if account is None or account["name"] in seen:
            continue
        seen.add(account["name"])
        users.append(account)
    return users


def _strict_accounts(state_dir):
    """Account rows for a mutation. Never silently overwrites a store it
    cannot parse: a corrupt file raises ValueError instead."""
    path = _users_path(state_dir)
    if not path.exists():
        return []
    payload = _read_json(path)
    if payload is None:
        raise ValueError("the local account store is corrupt; repair or remove "
                         "users.json before changing accounts")
    rows = payload.get("users")
    if not isinstance(rows, list):
        raise ValueError("the local account store is corrupt; repair or remove "
                         "users.json before changing accounts")
    users = []
    seen = set()
    for row in rows:
        account = _account_row(row)
        if account is None:
            raise ValueError("the local account store has an invalid entry; repair "
                             "or remove users.json before changing accounts")
        if account["name"] in seen:
            raise ValueError("the local account store has duplicate names; repair "
                             "or remove users.json before changing accounts")
        seen.add(account["name"])
        users.append(account)
    return users


def _save_accounts(state_dir, users):
    _atomic_write(_users_path(state_dir),
                  _dump({"version": 1, "users": users}), mode=0o600)


def _public_account(row):
    return {"name": row["name"], "role": row["role"],
            "created_at": row.get("created_at"), "last_login": row.get("last_login")}


def list_users(state_dir=None):
    """Public account rows, operators first. Tolerant: corrupt -> []."""
    users = _tolerant_accounts(state_dir)
    users.sort(key=lambda row: (0 if row["role"] == "operator" else 1, row["name"]))
    return [_public_account(row) for row in users]


def get_user(name, *, state_dir=None):
    """One public account row, or None for unknown/missing/corrupt."""
    wanted = _valid_name(name)
    if wanted is None:
        return None
    for row in _tolerant_accounts(state_dir):
        if row["name"] == wanted:
            return _public_account(row)
    return None


def create_user(name, password, role="member", *, state_dir=None, actor="operator"):
    """Create one account. Strict: invalid input or a duplicate name raises."""
    row, public = _create_account(name, password, role, state_dir)
    _audit(_state(state_dir), "user_created",
           {"name": public["name"], "role": public["role"], "actor": _safe_actor(actor)})
    return public


def _create_account(name, password, role, state_dir):
    state = _state(state_dir)
    with _LOCK:
        users = _strict_accounts(state)
        name = _require_name(name)
        role = _require_role(role)
        _require_password(password)
        if any(row["name"] == name for row in users):
            raise ValueError("an account named " + name + " already exists")
        if len(users) >= MAX_USERS:
            raise ValueError("the account store is full (" + str(MAX_USERS) + " accounts)")
        now = round(_now())
        row = {"name": name, "role": role, "password": _hash_password(password),
               "created_at": now, "last_login": None}
        users.append(row)
        _save_accounts(state, users)
        return row, _public_account(row)


def ensure_operator(name, password, *, state_dir=None):
    """Bootstrap one operator account; idempotent.

    - missing name -> create it as operator
    - existing operator -> return it unchanged (the password argument is not
      used, so a routine bootstrap can never reset a working password)
    - existing member while the store has no operator at all -> promote (the
      rescue path for a store that lost its last operator)
    - existing member while another operator exists -> ValueError; use
      set_role explicitly if that is really wanted, or choose another name.
    """
    state = _state(state_dir)
    with _LOCK:
        users = _strict_accounts(state)
        name = _require_name(name)
        _require_password(password)
        existing = next((row for row in users if row["name"] == name), None)
        if existing is not None:
            if existing["role"] == "operator":
                return {**_public_account(existing), "created": False, "promoted": False}
            if any(row["role"] == "operator" for row in users):
                raise ValueError("an account named " + name + " already exists as a member; "
                                 "choose another name or change its role explicitly")
            existing["role"] = "operator"
            _save_accounts(state, users)
            _audit(state, "user_role_changed",
                   {"name": name, "role": "operator", "actor": "bootstrap", "reason": "rescue"})
            return {**_public_account(existing), "created": False, "promoted": True}
        now = round(_now())
        row = {"name": name, "role": "operator", "password": _hash_password(password),
               "created_at": now, "last_login": None}
        users.append(row)
        _save_accounts(state, users)
        _audit(state, "user_created",
               {"name": name, "role": "operator", "actor": "bootstrap"})
        return {**_public_account(row), "created": True, "promoted": False}


def _operator_count(users):
    return sum(1 for row in users if row["role"] == "operator")


def change_password(name, password, *, state_dir=None, actor="operator"):
    """Replace one account's password and revoke that account's sessions."""
    state = _state(state_dir)
    with _LOCK:
        users = _strict_accounts(state)
        name = _require_name(name)
        _require_password(password)
        target = next((row for row in users if row["name"] == name), None)
        if target is None:
            raise ValueError("no account named " + name)
        target["password"] = _hash_password(password)
        _save_accounts(state, users)
        revoked = _revoke_user_locked(state, name)
        _audit(state, "user_password_changed",
               {"name": name, "sessions_revoked": revoked, "actor": _safe_actor(actor)})
        return {**_public_account(target), "sessions_revoked": revoked}


def set_role(name, role, *, state_dir=None, actor="operator"):
    """Change an account's role. The last operator cannot be demoted."""
    state = _state(state_dir)
    with _LOCK:
        users = _strict_accounts(state)
        name = _require_name(name)
        role = _require_role(role)
        target = next((row for row in users if row["name"] == name), None)
        if target is None:
            raise ValueError("no account named " + name)
        if target["role"] == role:
            return {**_public_account(target), "changed": False}
        if target["role"] == "operator" and _operator_count(users) <= 1:
            raise ValueError("the last operator cannot be demoted; create another "
                             "operator first")
        target["role"] = role
        _save_accounts(state, users)
        _audit(state, "user_role_changed",
               {"name": name, "role": role, "actor": _safe_actor(actor)})
        return {**_public_account(target), "changed": True}


def delete_user(name, *, state_dir=None, actor="operator"):
    """Delete one account and its saved chats. The last operator is protected."""
    state = _state(state_dir)
    with _LOCK:
        users = _strict_accounts(state)
        name = _require_name(name)
        target = next((row for row in users if row["name"] == name), None)
        if target is None:
            raise ValueError("no account named " + name)
        if target["role"] == "operator" and _operator_count(users) <= 1:
            raise ValueError("the last operator cannot be deleted; create another "
                             "operator first")
        users = [row for row in users if row["name"] != name]
        _save_accounts(state, users)
        revoked = _revoke_user_locked(state, name)
        chats_removed = _remove_tree(_users_root(state) / name)
        _audit(state, "user_deleted",
               {"name": name, "role": target["role"], "sessions_revoked": revoked,
                "chats_removed": chats_removed, "actor": _safe_actor(actor)})
        return {"name": name, "deleted": True, "sessions_revoked": revoked,
                "chats_removed": chats_removed}


def _remove_tree(path):
    """Best-effort recursive removal; False if anything is left behind."""
    path = Path(path)
    try:
        if not path.exists():
            return True
        children = sorted(path.rglob("*"), key=lambda item: len(item.parts), reverse=True)
        for child in children:
            try:
                if child.is_dir():
                    child.rmdir()
                else:
                    child.unlink()
            except OSError:
                pass
        try:
            path.rmdir()
        except OSError:
            pass
        return not path.exists()
    except OSError:
        return False


# ---------------------------------------------------------------------------
# sessions: state/users-sessions.json, token sha256 only
# ---------------------------------------------------------------------------

def _token_digest(token):
    return hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()


def _tolerant_sessions(state_dir):
    """{token_sha256: {user, created_at, expires_at}}; corrupt -> {}."""
    payload = _read_json(_sessions_path(state_dir))
    if payload is None or not isinstance(payload.get("sessions"), dict):
        return {}
    sessions = {}
    for digest, row in payload["sessions"].items():
        if not isinstance(digest, str) or len(digest) != 64:
            continue
        if not isinstance(row, dict) or not isinstance(row.get("user"), str):
            continue
        if not isinstance(row.get("expires_at"), (int, float)):
            continue
        if not isinstance(row.get("created_at"), (int, float)):
            row = dict(row)
            row["created_at"] = row["expires_at"]
        sessions[digest] = {"user": row["user"],
                            "created_at": int(row["created_at"]),
                            "expires_at": int(row["expires_at"])}
    return sessions


def _save_sessions(state_dir, sessions):
    _atomic_write(_sessions_path(state_dir),
                  _dump({"version": 1, "sessions": sessions}), mode=0o600)


def _prune_sessions(sessions, now):
    """Drop expired rows; returns (clean, changed)."""
    clean = {digest: row for digest, row in sessions.items()
             if row["expires_at"] > now}
    return clean, len(clean) != len(sessions)


def _issue_session_locked(state, name, now, ttl):
    """Create a session while already holding _LOCK."""
    token = secrets.token_urlsafe(32)
    digest = _token_digest(token)
    sessions = _tolerant_sessions(state)
    sessions, _ = _prune_sessions(sessions, now)
    mine = sorted((row["created_at"], token_hash)
                  for token_hash, row in sessions.items() if row["user"] == name)
    while len(mine) >= MAX_SESSIONS_PER_USER:
        sessions.pop(mine.pop(0)[1], None)
    while len(sessions) >= MAX_SESSIONS_GLOBAL:
        oldest = min(sessions.items(), key=lambda item: item[1]["created_at"])
        sessions.pop(oldest[0], None)
    expires_at = int(now) + int(ttl)
    sessions[digest] = {"user": name, "created_at": int(now), "expires_at": expires_at}
    _save_sessions(state, sessions)
    return token, expires_at


def has_accounts(state_dir=None) -> bool:
    """Fail-closed locked check for whether any account exists in users.json.

    Returns False ONLY when users.json does not exist or parses cleanly as an
    empty account list. If users.json exists but is corrupt or transiently
    unreadable, returns True so auth callers fail closed instead of granting
    legacy operator privileges!
    """
    state = _state(state_dir)
    with _LOCK:
        path = _users_path(state)
        if not path.exists():
            return False
        raw = _read_json(path)
        if not isinstance(raw, dict):
            return True  # corrupt/unreadable existing store -> fail closed!
        accounts = raw.get("users")
        if not isinstance(accounts, list):
            return True
        return len(accounts) > 0


def login(name, password, *, state_dir=None, ttl=None, remote=None):
    """Check a password and issue a session token.

    Runs PBKDF2 OUTSIDE _LOCK (preventing auth-stall DoS on verify_session) and
    spends EXACTLY ONE PBKDF2 computation whether the username exists or not
    (eliminating the 2x PBKDF2 username timing oracle!)."""
    state = _state(state_dir)
    ttl = SESSION_TTL_SECONDS if ttl is None else _clamp_ttl(ttl)
    now = _now()
    wanted = _valid_name(name)
    stored_hash = None
    with _LOCK:
        try:
            users = _strict_accounts(state)
        except ValueError:
            _record_login_event(state, "login_failed", name, remote=remote, now=now)
            return {"ok": False, "error": "the local account store is corrupt; "
                                           "recreate the bootstrap operator"}
        if wanted is not None:
            found = next((row for row in users if row["name"] == wanted), None)
            if found is not None:
                stored_hash = found.get("password")

    # Run EXACTLY ONE PBKDF2 outside _LOCK: _verify_password if found else _burn_password
    if stored_hash is not None:
        ok_pw = _verify_password(password, stored_hash)
    else:
        _burn_password(password)
        ok_pw = False

    if not ok_pw:
        _record_login_event(state, "login_failed", wanted or name,
                            remote=remote, now=now)
        if wanted is not None:
            _audit(state, "user_login_failed", {"name": wanted})
        return {"ok": False, "error": "invalid name or password"}

    with _LOCK:
        try:
            users = _strict_accounts(state)
        except ValueError:
            _record_login_event(state, "login_failed", name, remote=remote, now=now)
            return {"ok": False, "error": "the local account store is corrupt; "
                                           "recreate the bootstrap operator"}
        target = next((row for row in users if row["name"] == wanted), None)
        if target is None or target.get("password") != stored_hash:
            _record_login_event(state, "login_failed", wanted or name, remote=remote, now=now)
            return {"ok": False, "error": "invalid name or password"}
        target["last_login"] = round(now)
        _save_accounts(state, users)
        token, expires_at = _issue_session_locked(state, target["name"], now, ttl)
        _record_login_event(state, "login_ok", target["name"], remote=remote,
                            role=target["role"], now=now)
        _audit(state, "user_login", {"name": target["name"], "role": target["role"]})
        return {"ok": True, "user": target["name"], "role": target["role"],
                "token": token, "expires_at": expires_at}


def _clamp_ttl(ttl):
    try:
        value = int(ttl)
    except (TypeError, ValueError):
        return SESSION_TTL_SECONDS
    return value if 60 <= value <= 2_592_000 else SESSION_TTL_SECONDS


# ---------------------------------------------------------------------------
# email sign-in: the account side (magic_link.py proves the address)
# ---------------------------------------------------------------------------

EMAIL_MAX_CHARS = 254
EMAIL_RE = re.compile(
    r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}"
    r"@[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$")


def normalize_email(email):
    """A lower-cased, plausible email address, or ValueError."""
    if not isinstance(email, str):
        raise ValueError("enter an email address")
    text = email.strip().lower()
    if not text or len(text) > EMAIL_MAX_CHARS or EMAIL_RE.fullmatch(text) is None:
        raise ValueError("that does not look like an email address")
    return text


def email_account(email, *, state_dir=None):
    """The name of the account that signs in with this address, or None."""
    try:
        wanted = normalize_email(email)
    except ValueError:
        return None
    for row in _tolerant_accounts(state_dir):
        if row.get("email") == wanted:
            return row["name"]
    return None


def account_email(name, *, state_dir=None):
    """The address one account signs in with, or None."""
    wanted = _valid_name(name)
    for row in _tolerant_accounts(state_dir) if wanted else ():
        if row["name"] == wanted:
            return row["email"] if isinstance(row.get("email"), str) else None
    return None


def _name_for_email(email, taken):
    """An unused account name made from the address's local part."""
    base = re.sub(r"[^a-z0-9_-]+", "-", email.split("@", 1)[0]).strip("-_")
    if not base or not base[0].isalpha():
        base = "u" + base
    if len(base) < 2:
        base += "ser"
    base = base[:28]
    name, suffix = base, 1
    while name in taken:
        suffix += 1
        name = base + str(suffix)
    return name


def sign_in_with_email(email, *, state_dir=None, allow_new=False, attach_to=None,
                       ttl=None, remote=None):
    """Issue a session for the account that owns a proven email address.

    The caller has already proven that the person controls the address
    (magic_link.redeem does, with a one-time link). Three cases:
    attach_to names an account: that account takes the address and signs in;
    an account already uses the address: it signs in; otherwise a new account
    is created when allow_new is true or no account exists at all. A new
    account gets a name made from the address, a random password nobody knows
    (it signs in by email) and the operator role only when it is the very
    first account. Returns login()'s shape plus "created"; raises ValueError
    with a safe message when none of the cases applies."""
    state = _state(state_dir)
    ttl = SESSION_TTL_SECONDS if ttl is None else _clamp_ttl(ttl)
    wanted = normalize_email(email)
    now = _now()
    with _LOCK:
        users = _strict_accounts(state)
        owner = next((row for row in users if row.get("email") == wanted), None)
        created = False
        if attach_to is not None:
            target = next((row for row in users if row["name"] == _valid_name(attach_to)), None)
            if target is None:
                raise ValueError("that account no longer exists")
            if owner is not None and owner is not target:
                raise ValueError("that address already belongs to another account")
            target["email"] = wanted
        elif owner is not None:
            target = owner
        else:
            if users and not allow_new:
                raise ValueError("no account uses that email address")
            if len(users) >= MAX_USERS:
                raise ValueError("the account store is full (" + str(MAX_USERS) + " accounts)")
            target = {"name": _name_for_email(wanted, {row["name"] for row in users}),
                      "role": "operator" if not users else "member",
                      "password": _hash_password(secrets.token_urlsafe(32)),
                      "created_at": round(now), "last_login": None, "email": wanted}
            users.append(target)
            created = True
        target["last_login"] = round(now)
        _save_accounts(state, users)
        token, expires_at = _issue_session_locked(state, target["name"], now, ttl)
        _record_login_event(state, "login_ok", target["name"], remote=remote,
                            role=target["role"], now=now)
        if created:
            _audit(state, "user_created", {"name": target["name"], "role": target["role"],
                                           "actor": "email-link"})
        _audit(state, "user_login", {"name": target["name"], "role": target["role"],
                                     "method": "email-link"})
        return {"ok": True, "user": target["name"], "role": target["role"],
                "token": token, "expires_at": expires_at, "created": created}


def verify_session(token, *, state_dir=None):
    """The account name for a live session token, or None. Prunes on access."""
    state = _state(state_dir)
    if not isinstance(token, str) or not TOKEN_MIN_CHARS <= len(token) <= TOKEN_MAX_CHARS:
        return None
    now = int(_now())
    digest = _token_digest(token)
    with _LOCK:
        sessions = _tolerant_sessions(state)
        sessions, changed = _prune_sessions(sessions, now)
        row = sessions.get(digest)
        if row is None:
            if changed:
                _save_sessions(state, sessions)
            return None
        accounts = {account["name"] for account in _tolerant_accounts(state)}
        if row["user"] not in accounts:
            if _users_path(state).exists() and _read_json(_users_path(state)) is None:
                # The account store is corrupt: fail closed but do not delete
                # sessions that a repaired store may still own.
                return None
            sessions.pop(digest, None)
            _save_sessions(state, sessions)
            return None
        if changed:
            _save_sessions(state, sessions)
        return row["user"]


def get_user_by_session(token, *, state_dir=None):
    """One call for middleware: public account row behind a session, or None."""
    name = verify_session(token, state_dir=state_dir)
    if name is None:
        return None
    return get_user(name, state_dir=state_dir)


def revoke_session(token, *, state_dir=None):
    """Drop one session token; True if it existed."""
    state = _state(state_dir)
    if not isinstance(token, str) or not TOKEN_MIN_CHARS <= len(token) <= TOKEN_MAX_CHARS:
        return False
    digest = _token_digest(token)
    with _LOCK:
        sessions = _tolerant_sessions(state)
        if digest not in sessions:
            return False
        sessions.pop(digest, None)
        _save_sessions(state, sessions)
        return True


def logout(token, *, state_dir=None):
    """Revoke one session and audit it. revoke_session plus an event."""
    state = _state(state_dir)
    if not isinstance(token, str) or not TOKEN_MIN_CHARS <= len(token) <= TOKEN_MAX_CHARS:
        return False
    digest = _token_digest(token)
    with _LOCK:
        sessions = _tolerant_sessions(state)
        row = sessions.pop(digest, None)
        if row is None:
            return False
        _save_sessions(state, sessions)
        _audit(state, "user_logout", {"name": row["user"]})
        return True


def _revoke_user_locked(state, name):
    """Drop every session for a user while already holding _LOCK."""
    sessions = _tolerant_sessions(state)
    doomed = [digest for digest, row in sessions.items() if row["user"] == name]
    if not doomed:
        return 0
    for digest in doomed:
        sessions.pop(digest, None)
    _save_sessions(state, sessions)
    return len(doomed)


def revoke_user(name, *, state_dir=None):
    """Drop every session for one account; returns how many were removed."""
    state = _state(state_dir)
    wanted = _valid_name(name)
    if wanted is None:
        return 0
    with _LOCK:
        count = _revoke_user_locked(state, wanted)
    if count:
        _audit(state, "sessions_revoked", {"name": wanted, "sessions": count})
    return count


# ---------------------------------------------------------------------------
# bounded login audit: state/users-login-audit.jsonl
# ---------------------------------------------------------------------------

_LOGIN_AUDIT_LOCK = threading.Lock()


def _audit_text(value, limit):
    """Printable, bounded text for an audit field (never a credential)."""
    if value is None:
        return ""
    raw = str(value)[:max(1, int(limit))]
    return "".join(ch for ch in raw if 32 <= ord(ch) < 127)


def _login_audit_path(state_dir):
    return _state(state_dir) / LOGIN_AUDIT_FILE


def _record_login_event(state_dir, event, name=None, *, remote=None, role=None,
                        now=None):
    """Append one capped login-audit event; False (never raises) on failure.

    The row is {"at", "event", "name", "remote"} plus the role on a success.
    Passwords, hashes and session tokens are never accepted by this function,
    so they can never reach the file."""
    try:
        at = round(_now() if now is None else now)
        row = {"at": int(at), "event": _audit_text(event, 32),
               "name": _audit_text(name, MAX_LOGIN_AUDIT_NAME_CHARS),
               "remote": _audit_text(remote, MAX_LOGIN_AUDIT_REMOTE_CHARS) or "local"}
        if role in ROLES:
            row["role"] = role
        line = _dump(row)
        path = _login_audit_path(state_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOGIN_AUDIT_LOCK:
            lines = []
            if path.is_file():
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    lines = []
            lines.append(line)
            if len(lines) > MAX_LOGIN_AUDIT_LINES:
                lines = lines[-MAX_LOGIN_AUDIT_LINES:]
            _atomic_write(path, "\n".join(lines) + "\n", mode=0o600)
        return True
    except (OSError, ValueError, TypeError):
        return False


def _read_login_audit(state_dir):
    """Valid login-audit rows in file order (oldest first); tolerant."""
    path = _login_audit_path(state_dir)
    try:
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    events = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        event = row.get("event")
        at = row.get("at")
        if not isinstance(event, str) or not isinstance(at, (int, float)):
            continue
        clean = {"at": int(at), "event": _audit_text(event, 32),
                 "name": _audit_text(row.get("name"), MAX_LOGIN_AUDIT_NAME_CHARS),
                 "remote": _audit_text(row.get("remote"), MAX_LOGIN_AUDIT_REMOTE_CHARS) or "local"}
        if row.get("role") in ROLES:
            clean["role"] = row["role"]
        events.append(clean)
    return events


def login_audit(state_dir=None, limit=50):
    """The newest-first bounded login events: time, event, name, remote, role.

    Tolerant: a missing or corrupt audit file is [] and malformed lines are
    skipped. No password, password hash or session token is ever recorded."""
    try:
        limit = max(1, min(MAX_LOGIN_AUDIT_LINES, int(limit)))
    except (TypeError, ValueError):
        limit = 50
    return list(reversed(_read_login_audit(state_dir)))[:limit]


# ---------------------------------------------------------------------------
# per-identity chat rate limiting: a bounded token bucket
# ---------------------------------------------------------------------------

def clamp_chat_rate_limit(value):
    """Coerce one chat limit into 1..600; junk becomes the 30/min default."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT_CHAT_RATE_LIMIT_PER_MIN
    return max(MIN_CHAT_RATE_LIMIT_PER_MIN,
               min(MAX_CHAT_RATE_LIMIT_PER_MIN, number))


def chat_rate_limit_per_min(state_dir=None):
    """Effective per-user chat limit (settings override > env > 30, 1..600)."""
    value = None
    try:
        from .settings import get as get_setting
    except ImportError:
        get_setting = None
    if get_setting is not None:
        try:
            value = get_setting("chat_rate_limit_per_min", state_dir)
        except Exception:  # noqa: BLE001 - a broken registry falls back
            value = None
    if value is None:
        value = os.environ.get("HELIX_CHAT_RATE_LIMIT_PER_MIN")
    return clamp_chat_rate_limit(
        DEFAULT_CHAT_RATE_LIMIT_PER_MIN if value is None else value)


class ChatRateLimiter:
    """Bounded, thread-safe token bucket per chat identity.

    Capacity is the per-minute limit and refill is continuous at limit/60 per
    second, so a burst of "limit" requests is allowed and then one request per
    60/limit seconds. At most max_keys identities are remembered (the
    least-recently-used half is evicted), so distinct keys cannot grow the
    process without bound. allow() returns (allowed, retry_after_seconds)."""

    def __init__(self, max_keys=MAX_RATE_LIMIT_KEYS):
        try:
            max_keys = int(max_keys)
        except (TypeError, ValueError):
            max_keys = MAX_RATE_LIMIT_KEYS
        self.max_keys = max(1, max_keys)
        self._lock = threading.Lock()
        self._buckets = {}

    def allow(self, key, limit=None, now=None):
        if not isinstance(key, str) or not key:
            return True, 0
        limit = clamp_chat_rate_limit(
            DEFAULT_CHAT_RATE_LIMIT_PER_MIN if limit is None else limit)
        now = time.monotonic() if now is None else float(now)
        refill = limit / 60.0
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self.max_keys:
                    self._evict_locked()
                bucket = [float(limit), now]
                self._buckets[key] = bucket
            tokens, last = bucket
            elapsed = now - last
            if elapsed > 0:
                tokens = min(float(limit), tokens + elapsed * refill)
            bucket[1] = now
            if tokens >= 1.0:
                bucket[0] = tokens - 1.0
                return True, 0
            bucket[0] = tokens
            wait = (1.0 - tokens) / refill
            return False, max(1, int(math.ceil(wait - 1e-9)))

    def _evict_locked(self):
        drop = max(1, self.max_keys // 2)
        oldest = sorted(self._buckets.items(), key=lambda item: item[1][1])[:drop]
        for key, _bucket in oldest:
            self._buckets.pop(key, None)

    def reset(self):
        """Forget every bucket (tests and an explicit operator reset)."""
        with self._lock:
            self._buckets.clear()

    def size(self):
        """How many identities are currently remembered (bounded)."""
        with self._lock:
            return len(self._buckets)


_CHAT_LIMITER = ChatRateLimiter()


def enforce_chat_rate(key, *, limit=None, state_dir=None, now=None):
    """Take one chat token for key; returns (allowed, retry_after_seconds)."""
    if limit is None:
        limit = chat_rate_limit_per_min(state_dir)
    return _CHAT_LIMITER.allow(key, limit, now=now)


def reset_chat_rate_limiter():
    """Clear the process-wide chat buckets (used by tests and on demand)."""
    _CHAT_LIMITER.reset()


# ---------------------------------------------------------------------------
# saved chats: state/users/<name>/chats/<chat_id>.json
# ---------------------------------------------------------------------------

def _require_chat_id(chat_id):
    if not isinstance(chat_id, str) or CHAT_ID_RE.fullmatch(chat_id) is None:
        raise ValueError("invalid chat id")
    return chat_id


def _chat_path(state_dir, user, chat_id):
    return _chats_dir(state_dir, user) / (_require_chat_id(chat_id) + ".json")


def _clean_turn(row):
    """One valid stored turn, or None. Bounds are re-applied on read."""
    if not isinstance(row, dict):
        return None
    role = row.get("role")
    content = row.get("content")
    if not isinstance(role, str) or CHAT_ROLE_RE.fullmatch(role) is None:
        return None
    if not isinstance(content, str):
        return None
    at = row.get("at")
    turn = {"role": role, "content": content[:MAX_TURN_CHARS],
            "at": int(at) if isinstance(at, (int, float)) and not isinstance(at, bool) else 0}
    if isinstance(row.get("truncated_chars"), int) and row["truncated_chars"] > 0:
        turn["truncated_chars"] = int(row["truncated_chars"])
    meta = row.get("meta")
    if isinstance(meta, dict):
        cleaned = _clean_meta(meta)
        if cleaned is not None:
            turn["meta"] = cleaned
    return turn


def _read_chat(path, chat_id=None):
    """Full saved chat dict, or None for missing/corrupt. Never raises."""
    path = Path(path)
    payload = _read_json(path)
    if payload is None:
        return None
    raw_turns = payload.get("turns")
    if not isinstance(raw_turns, list):
        return None
    turns = [turn for turn in (_clean_turn(row) for row in raw_turns) if turn is not None]
    stored_id = payload.get("chat_id")
    if not isinstance(stored_id, str) or CHAT_ID_RE.fullmatch(stored_id) is None:
        stored_id = chat_id if isinstance(chat_id, str) else path.stem
    if CHAT_ID_RE.fullmatch(stored_id) is None:
        return None
    title = payload.get("title")
    if not isinstance(title, str) or not title:
        title = _derive_title(turns)
    title = _title(title)
    started = payload.get("started_at")
    updated = payload.get("updated_at")
    times = [turn["at"] for turn in turns if turn["at"]]
    started = int(started) if isinstance(started, (int, float)) else (min(times) if times else 0)
    updated = int(updated) if isinstance(updated, (int, float)) else (max(times) if times else started)
    dropped = payload.get("dropped_turns")
    return {"chat_id": stored_id, "title": title, "started_at": started,
            "updated_at": updated,
            "dropped_turns": int(dropped) if isinstance(dropped, int) and dropped > 0 else 0,
            "turns": turns}


def _derive_title(turns):
    for turn in turns:
        if turn["role"] == "user":
            return _title(turn["content"])
    return _title(turns[0]["content"]) if turns else "New chat"


def _title(text):
    clean = " ".join(str(text or "").split())
    if not clean:
        return "New chat"
    if len(clean) <= TITLE_CHARS:
        return clean
    return clean[:TITLE_CHARS - 3].rstrip() + "..."


def _clean_meta(meta):
    if not isinstance(meta, dict):
        return None
    try:
        text = _dump(meta)
    except (TypeError, ValueError):
        return None
    if len(text) > MAX_META_BYTES:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _save_chat(path, chat):
    _atomic_write(path, _dump(chat), mode=0o600)


def new_chat(state_dir, user):
    """Create (and return) one empty saved chat; the id is random 16 hex chars."""
    state = _state(state_dir)
    name = _require_name(user)
    now = round(_now())
    chat_id = secrets.token_hex(8)
    chat = {"version": 1, "chat_id": chat_id, "title": "New chat",
            "started_at": now, "updated_at": now, "dropped_turns": 0, "turns": []}
    with _LOCK:
        _save_chat(_chat_path(state, name, chat_id), chat)
        _prune_chats(state, name, keep_chat_id=chat_id)
    _audit(state, "chat_created", {"user": name, "chat_id": chat_id})
    return {"chat_id": chat_id, "title": "New chat", "started_at": now,
            "updated_at": now, "turns": 0}


def append_turn(state_dir, user, role, content, *, chat_id=None, meta=None, create=True):
    """Append one bounded turn to a saved chat and return {"chat_id","turn","turns"}.

    chat_id=None starts a new chat. A chat_id whose file does not exist starts
    that chat (so a caller may allocate ids); a corrupt existing chat raises
    ValueError rather than being overwritten. With create=False a chat that
    does not exist is left that way and None is returned: a reply that
    finishes after its chat was deleted must not bring the chat back. Title
    is the first user message truncated to 60 characters. Content is capped
    at 32 KiB per turn, MAX_TURNS_PER_CHAT keeps the newest turns and counts
    the dropped ones, and the per-user store is pruned oldest-first past 200
    chats / 16 MiB."""
    state = _state(state_dir)
    name = _require_name(user)
    if not isinstance(role, str) or CHAT_ROLE_RE.fullmatch(role) is None:
        raise ValueError("invalid chat role")
    if not isinstance(content, str):
        raise ValueError("chat content must be text")
    now = round(_now())
    if chat_id is None:
        chat_id = secrets.token_hex(8)
    chat_id = _require_chat_id(chat_id)
    new = False
    with _LOCK:
        path = _chat_path(state, name, chat_id)
        if path.exists():
            chat = _read_chat(path, chat_id)
            if chat is None:
                raise ValueError("this saved chat is corrupt; delete it or start a new one")
        elif not create:
            return None
        else:
            new = True
            chat = {"version": 1, "chat_id": chat_id, "title": "",
                    "started_at": now, "updated_at": now, "dropped_turns": 0,
                    "turns": []}
        turn = {"role": role, "content": content[:MAX_TURN_CHARS], "at": now}
        if len(content) > MAX_TURN_CHARS:
            turn["truncated_chars"] = len(content) - MAX_TURN_CHARS
        cleaned_meta = _clean_meta(meta)
        if cleaned_meta is not None:
            turn["meta"] = cleaned_meta
        chat["turns"].append(turn)
        if len(chat["turns"]) > MAX_TURNS_PER_CHAT:
            overflow = len(chat["turns"]) - MAX_TURNS_PER_CHAT
            chat["turns"] = chat["turns"][overflow:]
            chat["dropped_turns"] = int(chat.get("dropped_turns") or 0) + overflow
        if not chat.get("title") or chat.get("title") == "New chat":
            chat["title"] = _derive_title(chat["turns"])
        chat["updated_at"] = now
        _save_chat(path, chat)
        _prune_chats(state, name, keep_chat_id=chat_id)
    if new:
        _audit(state, "chat_created", {"user": name, "chat_id": chat_id})
    return {"chat_id": chat_id, "turn": len(chat["turns"]), "turns": len(chat["turns"])}


def list_chats(state_dir, user, limit=20):
    """Chat summaries newest first. Tolerant: corrupt files are skipped."""
    name = _valid_name(user)
    if name is None:
        return []
    try:
        limit = max(1, min(MAX_CHATS_PER_USER,
                            int(limit) if limit is not None else 20))
    except (TypeError, ValueError):
        limit = 20
    chat_dir = _users_root(_state(state_dir)) / name / "chats"
    try:
        paths = [path for path in chat_dir.glob("*.json") if path.is_file()]
    except OSError:
        return []
    summaries = []
    for path in paths:
        chat = _read_chat(path)
        if chat is None:
            continue
        summaries.append({"chat_id": chat["chat_id"], "title": chat["title"],
                          "started_at": chat["started_at"],
                          "updated_at": chat["updated_at"],
                          "turns": len(chat["turns"]),
                          "dropped_turns": chat["dropped_turns"]})
    summaries.sort(key=lambda row: (row["updated_at"], row["chat_id"]), reverse=True)
    return summaries[:limit]


def get_chat(state_dir, user, chat_id):
    """One full saved chat (turns and a messages alias), or None."""
    name = _valid_name(user)
    if name is None or not isinstance(chat_id, str) or CHAT_ID_RE.fullmatch(chat_id) is None:
        return None
    chat = _read_chat(_users_root(_state(state_dir)) / name / "chats" / (chat_id + ".json"),
                      chat_id)
    if chat is None:
        return None
    chat["messages"] = chat["turns"]
    return chat


def delete_chat(state_dir, user, chat_id):
    """Delete one saved chat; True if it existed. Corrupt/missing -> False."""
    state = _state(state_dir)
    name = _valid_name(user)
    if name is None or not isinstance(chat_id, str) or CHAT_ID_RE.fullmatch(chat_id) is None:
        return False
    with _LOCK:
        path = _users_root(state) / name / "chats" / (chat_id + ".json")
        try:
            if not path.is_file():
                return False
            path.unlink()
        except OSError:
            return False
    _audit(state, "chat_deleted", {"user": name, "chat_id": chat_id})
    return True


def clear_chats(state_dir, user):
    """Delete every saved chat for one user; returns {"cleared": n}."""
    state = _state(state_dir)
    name = _require_name(user)
    count = 0
    with _LOCK:
        chat_dir = _users_root(state) / name / "chats"
        try:
            paths = [path for path in chat_dir.glob("*.json") if path.is_file()]
        except OSError:
            paths = []
        for path in paths:
            try:
                path.unlink()
                count += 1
            except OSError:
                continue
    _audit(state, "chat_cleared", {"user": name, "chats": count})
    return {"cleared": count}


def _prune_chats(state_dir, user, keep_chat_id=None):
    """Oldest-first pruning past MAX_CHATS_PER_USER and MAX_USER_STORE_BYTES.

    Never prunes keep_chat_id (the chat currently being written). Audits one
    chats_pruned event when anything is removed."""
    chat_dir = _users_root(_state(state_dir)) / user / "chats"
    try:
        entries = []
        for path in chat_dir.glob("*.json"):
            try:
                stat = path.stat()
            except OSError:
                continue
            entries.append([stat.st_mtime, path.name, path, stat.st_size])
    except OSError:
        return 0
    entries.sort(key=lambda entry: (entry[0], entry[1]))
    pruned = 0

    def take_victim():
        for index, entry in enumerate(entries):
            if keep_chat_id is not None and entry[1] == keep_chat_id + ".json":
                continue
            del entries[index]
            return entry
        return None

    while len(entries) > MAX_CHATS_PER_USER:
        victim = take_victim()
        if victim is None:
            break
        try:
            victim[2].unlink()
            pruned += 1
        except OSError:
            break
    while sum(entry[3] for entry in entries) > MAX_USER_STORE_BYTES:
        victim = take_victim()
        if victim is None:
            break
        try:
            victim[2].unlink()
            pruned += 1
        except OSError:
            break
    if pruned:
        _audit(state_dir, "chats_pruned", {"user": user, "chats": pruned})
    return pruned


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

def multiuser_enabled(state_dir=None):
    """Is the local multi-user account layer enabled? The settings registry
    owns the answer when it is importable (switch "multiuser" -> HELIX_MULTIUSER,
    default True); otherwise the environment decides, and with neither an
    existing account store is the evidence. A broken settings module falls back
    the same way instead of breaking login."""
    state = _state(state_dir)
    try:
        from .settings import enabled
    except ImportError:
        return _multiuser_fallback(state)
    try:
        return bool(enabled("multiuser", state))
    except Exception:  # a broken registry must never break the account store
        return _multiuser_fallback(state)


def _multiuser_fallback(state):
    raw = os.environ.get("HELIX_MULTIUSER")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return _users_path(state).is_file()


def health(state_dir=None):
    """Tolerant diagnostics for the account store, sessions, chats, the
    bounded login audit and the effective chat rate limit.

    Never raises: missing pieces are 0 and every problem is a short issue
    string. Files that fail to parse are counted in "corrupt"."""
    result = {"present": False, "users": 0, "operators": 0, "sessions": 0,
              "chats": 0, "corrupt": 0, "issues": [], "multiuser": False,
              "login_events": 0,
              "chat_rate_limit_per_min": DEFAULT_CHAT_RATE_LIMIT_PER_MIN}
    try:
        state = _state(state_dir)
    except (TypeError, ValueError):
        result["issues"].append("state directory is not a path")
        return result
    try:
        users_file = _users_path(state)
        result["present"] = users_file.is_file()
        if not result["present"]:
            result["issues"].append("no accounts yet: bootstrap one operator")
        else:
            payload = _read_json(users_file)
            if payload is None or not isinstance(payload.get("users"), list):
                result["corrupt"] += 1
                result["issues"].append("users.json is unreadable")
            else:
                seen = set()
                for row in payload["users"]:
                    account = _account_row(row)
                    if account is None or account["name"] in seen:
                        result["corrupt"] += 1
                        continue
                    seen.add(account["name"])
                    result["users"] += 1
                    if account["role"] == "operator":
                        result["operators"] += 1
                if result["users"] and not result["operators"]:
                    result["issues"].append("no operator account: the CLI bootstrap operator is needed")
        sessions_file = _sessions_path(state)
        if sessions_file.is_file():
            payload = _read_json(sessions_file)
            rows = payload.get("sessions") if isinstance(payload, dict) else None
            if not isinstance(rows, dict):
                result["corrupt"] += 1
                result["issues"].append("users-sessions.json is unreadable")
            else:
                now = int(_now())
                for row in rows.values():
                    if isinstance(row, dict) and isinstance(row.get("expires_at"), (int, float)) \
                            and row["expires_at"] > now:
                        result["sessions"] += 1
        users_root = _users_root(state)
        if users_root.is_dir():
            try:
                for user_dir in users_root.iterdir():
                    if not user_dir.is_dir():
                        continue
                    chat_dir = user_dir / "chats"
                    if not chat_dir.is_dir():
                        continue
                    for path in chat_dir.glob("*.json"):
                        if _read_chat(path) is None:
                            result["corrupt"] += 1
                        else:
                            result["chats"] += 1
            except OSError:
                result["issues"].append("saved chats could not be scanned")
        try:
            result["login_events"] = len(_read_login_audit(state))
        except (OSError, ValueError, TypeError):
            result["issues"].append("login audit could not be read")
        try:
            result["chat_rate_limit_per_min"] = chat_rate_limit_per_min(state)
        except Exception:  # noqa: BLE001 - diagnostics never break on a registry
            result["chat_rate_limit_per_min"] = DEFAULT_CHAT_RATE_LIMIT_PER_MIN
        result["multiuser"] = bool(multiuser_enabled(state))
    except OSError:
        result["issues"].append("account state could not be read")
    result["issues"] = result["issues"][:20]
    return result
