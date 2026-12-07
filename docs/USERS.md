# USERS — local accounts, sessions and per-user saved chats

This machine is shared with other people, so the dashboard has ordinary local
username/password accounts: a chat is saved under the account that sent it, and
the dashboard grows a login card, a saved-chat list, and Settings/Company
panels. `qwen_learning/users.py` is the whole account layer; the service
wires it into `POST /api/user/login`, `GET /api/user/me`,
`POST /api/user/logout`, `GET`/`POST /api/chats`,
`GET /api/user/audit`, and an optional `chat_id` on
`/api/chat` and `/api/chat-stream`. Chat requests are rate
limited per identity, and sign-in successes/failures are recorded in a
bounded audit file.

Status: local-only by design, ON once an account exists. 77 tests / 89 subtests
green in `tests/test_users.py` (2 skips: POSIX file modes on Windows). The
multi-user hardening (chat rate limit, bounded sign-in audit, audit API/CLI) is
covered there and in `tests/test_service.py` / `tests/test_settings.py`.

```powershell
python -m pytest tests/test_users.py tests/test_service.py tests/test_settings.py -q
```

## What this is — and is not

It is **per-user attribution plus saved chats on one machine**:

- the existing serve session token (`X-Qwen-Token`, embedded in the page)
  still gates the transport on every request;
- an account session (`X-Qwen-User` + `X-Qwen-Session`) only says
  which local person a request belongs to and namespaces their chats;
- while no account exists (or the `multiuser` switch is off) the
  token-only request keeps the old behaviour and is treated as the legacy
  `operator` identity — nothing is locked out before the first account is
  registered.

It is **not** internet authentication. Do not expose the serve to the network
and call it "logins"; see `docs/TLS.md` for the token/TLS story and the
honest warning about the token embedded in the page.

## Bootstrap

The first operator has to exist before anyone can sign in. The `users`
CLI subcommand is the bootstrap surface; it prompts for the password without
echoing it, and `--password-stdin` reads it from a pipe for scripts:

```powershell
# operator bootstrap: prompts for the password
python -m qwen_learning --state state users add alice --role operator
# scripts can pipe the password instead
'an example local password' | python -m qwen_learning --state state users add bob --role member --password-stdin
python -m qwen_learning --state state users list
'alice new password' | python -m qwen_learning --state state users passwd alice --password-stdin
python -m qwen_learning --state state users delete bob
```

The module-level equivalent of the first operator bootstrap is
`ensure_operator(name, password, state_dir=...)`: it is idempotent (a
second call returns the existing operator unchanged and **never resets a
working password**) and also rescues a store that somehow has no operator.
The CLI `users add` is the create-only form (a duplicate name is an
error) and sets the role explicitly; `users passwd` is the password
reset.

```powershell
python -c "from qwen_learning.users import ensure_operator; print(ensure_operator('alice', 'a long local password', state_dir='state'))"
```

Use `change_password(name, password, state_dir=...)` (CLI:
`users passwd`) to reset one.

The invariant is: an account store with operators can never lose its last
operator. Deleting or demoting the only `operator` raises, and a store
with no operator at all can be rescued by `ensure_operator` under an
existing member name (promote) or a new name (create). Up to 64 accounts are
accepted.

## Password storage

- **PBKDF2-HMAC-SHA256**, 240,000 iterations, a separate 16-byte
  `secrets.token_bytes` salt per account, 32-byte digest.
- Stored as `pbkdf2_sha256$240000$<salt_hex>$<hash_hex>` in
  `state/users.json`; verification is `hmac.compare_digest`.
- Plaintext passwords are never stored, logged, audited or returned. A
  password is 8..200 characters; NUL characters are rejected.
- An unknown name still spends one PBKDF2 run (a fixed dummy record) so a
  local observer cannot distinguish "no such user" from "wrong password" by
  timing, and the error text is identical for both.
- Passwords are local-machine credentials. An attacker who can read the state
  directory can take the hashes offline and guess. Pick a real password.

`state/users.json` is one JSON object:

```json
{"version": 1, "users": [{"name": "alice", "role": "operator",
  "password": "pbkdf2_sha256$240000$...$...", "created_at": 1796583232,
  "last_login": 1796583299}]}
```

## Sessions

- `login()` issues `secrets.token_urlsafe(32)`; only the **sha256
  hex digest** of the token is stored, with the user and expiry, in
  `state/users-sessions.json`. The token itself never touches disk.
- Default TTL is 43,200 seconds (12 hours); `login(..., ttl=...)` accepts
  60..2,592,000 seconds. Expired sessions are pruned on every access.
- Caps: 8 sessions per user, 64 globally; the oldest are dropped first.
- `verify_session(token)` returns the account name or `None`;
  `revoke_session`/`logout` drop one token; `revoke_user`
  drops all tokens for one account. A password change and an account deletion
  revoke that account's sessions.
- The browser keeps the account token in `sessionStorage` (per tab,
  survives a refresh, gone when the tab closes), never in persistent page
  storage. API calls send `X-Qwen-User` and `X-Qwen-Session` in
  addition to `X-Qwen-Token`.
- Logging out in one tab removes that tab's token; other sessions stay valid
  until they expire or are revoked.

## Saved chats

One bounded JSON file per chat, mode 0600 where the OS supports it:

```text
state/users/<name>/chats/<16-hex-chat-id>.json
state/users/<name>/chat-context.json     # rolling context for commands.py
```

- `append_turn(state_dir, user, role, content, chat_id=None, meta=None)`
  appends one turn and returns `{"chat_id", "turn", "turns"}`.
- Title = the first user message truncated to 60 characters.
- Bounds: 200 chats per user (oldest pruned first), 200 turns per chat (oldest
  dropped, counted in `dropped_turns`), 32 KiB per turn (truncated with
  a `truncated_chars` marker), 16 MiB per user store; chat ids are 16
  lowercase hex characters. Meta is JSON-only and capped at 2 KiB.
- Reads are tolerant: a missing or corrupt chat file is skipped / `None`
  and counted by `health()`, never an exception. Writing into a corrupt
  chat is refused instead of silently overwriting it.
- Files are written atomically (temp file in the same directory, fsync,
  `os.replace`), so a crash leaves the previous version intact and no
  temp litter behind.
- `user_chat_dir(state_dir, "alice")` returns `state/users/alice`,
  which is a valid state directory for `qwen_learning.commands` —
  `load_context`, `append_turn` and `save_context` therefore
  keep the rolling chat context per user with no changes to commands.py. The
  service uses it for logged-in chats; legacy/token-only chats keep using the
  shared state dir.
- Structural chat changes are audited (`chat_created`,
  `chat_deleted`, `chat_cleared`, `chats_pruned`);
  individual turns are not, so a chat-heavy day cannot flush the bounded audit
  trail.

`health(state_dir)` is the tolerant diagnostic: account/session/chat
counts, sign-in event count, the effective chat rate limit, the
`corrupt` file count, and short issue strings. It never raises.

## Password reset

There is no email or token reset flow, by design: a forgotten password is an
operator action on the machine, not a self-service surprise.

```powershell
python -m qwen_learning --state state users passwd alice
'a new long local password' | python -m qwen_learning --state state users passwd alice --password-stdin
```

The CLI prompts without echoing when `--password-stdin` is omitted. A
reset replaces the PBKDF2 hash (240k iterations, a fresh 16-byte salt)
atomically, revokes every live session for that account (other tabs must sign
in again), and appends `user_password_changed` to the policy audit trail.
It never echoes or records the old or the new password. The dashboard has no
reset control: only an operator with filesystem/CLI access can reset.

Deleting or demoting the last operator is still refused; if every operator is
lost, `ensure_operator(name, password)` (or
`users add NAME --role operator`) is the rescue path.

## Chat rate limit

`/api/chat` and `/api/chat-stream` are limited per identity by a
bounded in-process token bucket: capacity is the per-minute limit and it
refills continuously at limit/60 per second. The key is the signed-in account;
for the legacy token identity it falls back to the remote address, so the old
single-operator workflow is still limited per client. A request over the limit
gets 429 with `{"error","retry_after","limit_per_min"}` and an HTTP
`Retry-After` header. The bucket remembers at most 512 identities (the
least-recently-used half is evicted), so distinct keys cannot grow the process
without bound.

The switch is `chat_rate_limit_per_min` (registry name, env
`HELIX_CHAT_RATE_LIMIT_PER_MIN`, default 30, accepted 1..600):

```powershell
python -m qwen_learning --state state settings set chat_rate_limit_per_min 10
python -m qwen_learning --state state settings reset chat_rate_limit_per_min
```

The dashboard Settings tab and `POST /api/settings` (operator-only) do
the same. This is separate from the older service-wide per-token limiter
(`rate_limit_per_min`, default 60) which still applies to every request.
The chat limiter is per process and starts full again on restart; it is not a
distributed throttle.

## Sign-in audit

Every successful and failed local sign-in appends one row to
`state/users-login-audit.jsonl` (atomic, mode 0600 where supported,
capped at the 1024 newest events):

```json
{"at": 1796596295, "event": "login_ok", "name": "alice",
 "remote": "203.0.113.7", "role": "operator"}
{"at": 1796596295, "event": "login_failed", "name": "alice",
 "remote": "203.0.113.7"}
```

Only the time, event, account name, remote address and (on success) role are
recorded. Passwords, password hashes, session tokens, chat content and other
request detail never are. Reads are tolerant: a missing or corrupt file is an
empty history and malformed lines are skipped.

```powershell
python -m qwen_learning --state state users audit --limit 20
```

prints `{"events": [...]}` newest first. Operators can also
`GET /api/user/audit?limit=N` (1-200, default 20; 401 without a session
once accounts exist, 403 for a member); the dashboard Settings tab shows the
last 20 with a Refresh button, rendered as text only. This file is separate
from the policy audit trail, which also records `user_login` /
`user_login_failed` but without the remote address.

## Audit events

Every account and chat-management mutation appends one entry to
`<state>/policy-audit.jsonl` through `qwen_learning.audit`:
`user_created`, `user_role_changed`, `user_password_changed`,
`user_deleted`, `user_login`, `user_login_failed`,
`user_logout`, `sessions_revoked`, `chat_created`,
`chat_deleted`, `chat_cleared`, `chats_pruned`. The detail
carries names, roles, counts and chat ids — never a password, password hash or
session token.

## The HTTP surface

All routes sit behind the existing service guard (loopback Host, Origin and
Sec-Fetch-Site checks, `X-Qwen-Token`). Account routes additionally
resolve the `X-Qwen-User`/`X-Qwen-Session` pair:

| Route | Who | Notes |
| --- | --- | --- |
| `POST /api/user/login` `{name,password}` | any token holder | 200 with `ok/user/role/token/expires_at`; bad credentials are 401 `invalid name or password` |
| `POST /api/user/logout` | signed in | revokes the presented session; returns `{"logged_out": true}` |
| `GET /api/user/me` | any token holder | `{"logged_in":true,...,"legacy":false}`; `{"logged_in":false,"login_required":true}` when accounts exist and no valid session; legacy operator while no accounts exist (or multiuser is off) |
| `GET /api/chats?limit=N` | signed in / legacy | `{"user","chats":[{chat_id,title,started_at,updated_at,turns,dropped_turns}]}`; 401 without a session once accounts exist |
| `POST /api/chats` | signed in / legacy | `{op:"list"|"new"|"get"|"delete"}`; `new` creates an empty chat |
| `GET /api/user/audit?limit=N` | operator only | `{"user","events":[{at,event,name,remote,role?}],"limit","cap"}`; 401/403 as noted, 400 for a bad limit |
| `POST /api/chat`, `/api/chat-stream` | signed in / legacy | optional `chat_id`; the response (and the stream's `start`/`stats` events) carries the persisted `chat_id` and `user`; 429 with `retry_after` + `Retry-After` when the per-identity chat limit is exhausted |
| `GET /api/settings`, `POST /api/settings` | read: any session; write: operator only | list returns the settings summary; `{op:"toggle"|"set"|"reset"}` mutations are 403 for members |
| `GET /api/company`, `POST /api/company` | read: any; write: operator only | mode/boss/members/assignments; `set_mode`/`spawn`/`assign`/`tick` |

The dashboard stores the account token in `sessionStorage`, sends the
two headers on chat/chat-history/settings calls, renders saved messages with
`textContent` only, shows operator-only controls disabled for members,
and offers "Continue as operator (shared token)" only when probing shows the
serve still allows the legacy token-only path.

## Turning it off, and removing it

The `multiuser` switch (registry name `multiuser`, env
`HELIX_MULTIUSER`, default on) decides whether the account layer is
active. With it off — or while no account exists — the service treats the
token-only request as the legacy operator and uses the shared state dir,
exactly the pre-accounts behaviour. Existing accounts and saved chats stay on
disk untouched.

```powershell
# inspect every switch and its effective source
python -m qwen_learning --state state settings list
# disable the account layer (token-only legacy mode)
python -m qwen_learning --state state settings set multiuser off
# re-enable
python -m qwen_learning --state state settings set multiuser on
```

Operators can do the same from the dashboard Settings tab (or
`POST /api/settings {"op":"toggle","name":"multiuser"}`); members see the
read-only view.

To remove the layer completely, stop the serve and delete the account files by
hand: `state/users.json`, `state/users-sessions.json`, and
`state/users/` (per-user chats). This is deliberately not a UI action.
Deleting one account through the module (`delete_user`) also removes that
account's saved chats and revokes its sessions.

## Threat model and honest limits

The threat model is **other people at this machine**, not strangers on the
network:

- **The serve token is still the transport gate.** Anyone who has the token
  (e.g. from the served page, `--token`, or a leaked URL) can call the
  API. Accounts add attribution and per-user chat storage on top of that; they
  do not replace it.
- **The state directory is not encrypted.** On Windows, POSIX `0600` is
  cosmetic — any process running as the same OS user (or with access to the
  state dir) can read `users.json`, the session digests and every saved
  chat. Use OS accounts / disk encryption if that matters; 0600 is enforced in
  practice on Linux/macOS.
- **Bearer sessions.** The account token is a bearer credential in the browser
  tab. The page has a strict CSP, no external assets and renders dynamic values
  through `textContent`, but a same-origin compromise (XSS elsewhere, a
  malicious extension, devtools on the machine) can read it.
- **No per-account lockout.** A wrong password costs one PBKDF2 run
  (~51 ms here) and the service keeps its global rate limit (60 requests/min
  by default, `HELIX_RATE_LIMIT_PER_MIN`). Sign-in attempts are not
  limited per account; the bounded sign-in audit records them, it does not
  block them. Use real passwords and keep the serve on loopback.
- **The chat limit is a burst limit, not a quota.** `chat_rate_limit_per_min`
  bounds how fast one identity can call `/api/chat`; it is held in process
  memory, starts full after a restart, and a signed-in user can stop their own
  work by exceeding it (wait `retry_after` seconds). The sign-in audit is
  bounded at 1024 newest events and local to this state directory; it is not a
  tamper-proof security log.
- **No TLS story here.** The token and prompts would travel in cleartext over
  a non-local bind. See `docs/TLS.md`; do not expose this publicly
  without TLS, and remember the page embeds the serve token.
- **No password reset flow.** A forgotten password is reset by an operator on
  the machine (`change_password`), not by an email link. A deleted
  account's chats are removed with it.
- **Local correctness, not multi-machine identity.** There is no sync, no
  directory service, and no account creation from the dashboard; an operator
  or the CLI creates accounts.
- **Corruption is surfaced, not hidden.** Reads degrade to empty results and
  `health()` reports the corrupt file count; mutations refuse to
  overwrite a store they cannot parse.

## Tests

`tests/test_users.py` covers: PBKDF2 format/roundtrip and no plaintext on
disk, wrong/unknown credentials returning one generic error, duplicate and
name-rule validation, the last-operator rule, idempotent operator bootstrap,
session issue/verify/logout/revoke, expiry and pruning under a mocked clock,
session caps, corrupt-store tolerance, chat append/list/get/delete and user
isolation, per-user `commands` context, title truncation and all size
bounds, atomic writes (a failed write leaves the old store usable), audit
events without secrets, `multiuser` resolution through the settings
registry with an honest fallback, the chat token bucket (exhaustion,
retry-after, refill, per-key isolation, key eviction, setting/env resolution),
the capped sign-in audit (success/failure rows with remote, ordering, cap,
redaction, corrupt-file tolerance, CLI), and the dashboard page: login card,
saved-chat list, identity/sign-in audit card, Settings and Company panels
present; no `innerHTML`; token embedding kept; the inline script passes
`node --check`; its session helpers run under node against a stubbed
`sessionStorage`; and the served page carries the same mounts. The
service-side tests cover the 429 paths on `/api/chat` and
`/api/chat-stream`, the operator-only `/api/user/audit` route, the
legacy token operator path before accounts exist, and remote-address recording
through a real login.


## Failed-login throttle

The HTTP serve keeps a bounded in-process failure counter per remote address
and account name: five failed sign-ins within five minutes return HTTP 429
with a retry_after value. A successful login clears that key; another remote is
unaffected. The counter resets on service restart and is not a persistent
lockout store (the CLI is not affected).


## Open registration

Set `open_registration` (HELIX_OPEN_REGISTRATION) to on to allow signed-out local
users to create member accounts from the Account panel. Off keeps registration
operator-only. The first account on a fresh store is always an operator. This is
a local trust-boundary feature; the shared UI transport token still gates access.
