"""One-time email sign-in links ("magic links") for local accounts.

A person types an email address; HELIX mails that address a link that works
once and for fifteen minutes. Opening it proves they control the address, so
it signs them in - and creates their account first when the server allows
new accounts (open registration, or no account exists yet). A signed-in
person can use the same link to add an address to the account they have.

What is stored: only the sha256 of each pending token, with the address and
an expiry, in <state>/users-magic.json (mode 0600, atomic, bounded). The
token itself exists only in the mailed link. Redeeming removes it.

Outgoing mail uses the SMTP server named by the settings smtp_host,
smtp_port, smtp_security, smtp_user and smtp_from. The mailbox password is a
secret: it is read from the environment (HELIX_SMTP_PASSWORD) or, when an
operator saved one from the Settings page, from <state>/mail-secret.json
(mode 0600). It is never returned by any function here, never logged and
never audited.

Honest limits: this is the same local trust boundary as password accounts
(see users.py). The link is only as private as the mailbox it is sent to,
and mail-secret.json holds the mailbox password in clear text because SMTP
needs it that way; file mode 0600 is best effort on Windows.
"""
from __future__ import annotations

import os
import secrets
import smtplib
import ssl
import threading
import time
from email.message import EmailMessage
from urllib.parse import urlsplit

from . import users

LINK_TTL_SECONDS = 900
MAX_PENDING = 64
MAX_PENDING_PER_EMAIL = 3
STORE_FILE = "users-magic.json"
SECRET_FILE = "mail-secret.json"
SECRET_ENV = "HELIX_SMTP_PASSWORD"
SMTP_TIMEOUT_SECONDS = 15
MAX_SECRET_CHARS = 512
SECURITY = ("starttls", "ssl", "none")
INVALID_LINK = "This sign-in link is not valid any more. Ask for a new one."

_LOCK = threading.RLock()


class MailError(ValueError):
    """Outgoing mail is not set up, or the mail server refused the message."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def _setting(name, state_dir, default):
    try:
        from .settings import get
        value = get(name, state_dir)
    except Exception:  # noqa: BLE001 - a broken settings file means "not configured"
        return default
    return default if value is None else value


def _saved_secret(state_dir):
    payload = users._read_json(users._state(state_dir) / SECRET_FILE)
    value = payload.get("password") if isinstance(payload, dict) else None
    return value if isinstance(value, str) and value else ""


def _password(state_dir):
    return os.environ.get(SECRET_ENV) or _saved_secret(state_dir)


def mail_config(state_dir=None):
    """The outgoing-mail settings in effect, without the password."""
    host = str(_setting("smtp_host", state_dir, "")).strip()
    security = str(_setting("smtp_security", state_dir, "starttls")).strip().lower()
    port = _setting("smtp_port", state_dir, 587)
    user = str(_setting("smtp_user", state_dir, "")).strip()
    sender = str(_setting("smtp_from", state_dir, "")).strip()
    if not sender:
        sender = user if "@" in user else "helix@localhost"
    return {"host": host, "port": port if type(port) is int and 1 <= port <= 65535 else 587,
            "security": security if security in SECURITY else "starttls",
            "user": user, "sender": sender}


def available(state_dir=None):
    """True when people can ask for a sign-in link: accounts are on, the
    feature is on and an outgoing mail server is named."""
    try:
        if not users.multiuser_enabled(state_dir):
            return False
    except Exception:  # noqa: BLE001
        return False
    return bool(_setting("magic_link", state_dir, True)) and bool(mail_config(state_dir)["host"])


def status(state_dir=None):
    """What an operator needs to see to set mail up. No secret values."""
    config = mail_config(state_dir)
    source = ("server environment" if os.environ.get(SECRET_ENV)
              else "saved here" if _saved_secret(state_dir) else None)
    return {"links_enabled": bool(_setting("magic_link", state_dir, True)),
            "mail_server": config["host"] or None, "ready": available(state_dir),
            "port": config["port"], "security": config["security"],
            "username": config["user"] or None, "sender": config["sender"],
            "password": "set" if source else "not set", "password_source": source,
            "pending_links": pending(state_dir)}


def set_password(value, *, state_dir=None, actor="operator"):
    """Save (or, with an empty value, forget) the mailbox password an
    operator typed. Returns status(); the value is never echoed or audited."""
    if not isinstance(value, str) or "\x00" in value or len(value) > MAX_SECRET_CHARS:
        raise ValueError("the mailbox password must be text of at most "
                         + str(MAX_SECRET_CHARS) + " characters")
    path = users._state(state_dir) / SECRET_FILE
    with _LOCK:
        if value:
            users._atomic_write(path, users._dump({"version": 1, "password": value}), mode=0o600)
        else:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
    users._audit(users._state(state_dir), "mail_password_changed",
                 {"actor": users._safe_actor(actor), "set": bool(value)})
    return status(state_dir)


# ---------------------------------------------------------------------------
# sending
# ---------------------------------------------------------------------------

def send(to, subject, body, *, state_dir=None):
    """Send one plain-text message through the configured mail server.
    Raises MailError with a short, safe reason on any failure."""
    config = mail_config(state_dir)
    if not config["host"]:
        raise MailError("no outgoing mail server is set")
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = config["sender"]
    message["To"] = users.normalize_email(to)
    message.set_content(body)
    password = _password(state_dir)
    try:
        if config["security"] == "ssl":
            server = smtplib.SMTP_SSL(config["host"], config["port"], timeout=SMTP_TIMEOUT_SECONDS,
                                      context=ssl.create_default_context())
        else:
            server = smtplib.SMTP(config["host"], config["port"], timeout=SMTP_TIMEOUT_SECONDS)
        with server:
            if config["security"] == "starttls":
                server.starttls(context=ssl.create_default_context())
            if config["user"] and password:
                server.login(config["user"], password)
            server.send_message(message)
    except smtplib.SMTPAuthenticationError:
        raise MailError("the mail server rejected the username or password") from None
    except smtplib.SMTPException as exc:
        raise MailError("the mail server refused the message (" + type(exc).__name__ + ")") from None
    except (OSError, ValueError) as exc:
        raise MailError("the mail server could not be reached (" + type(exc).__name__ + ")") from None
    return True


def checked_base_url(text):
    """A configured public address as scheme://host[:port][/path], or ValueError."""
    url = urlsplit(str(text).strip())
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password \
            or url.query or url.fragment:
        raise ValueError("the public address must look like http://name-or-ip:port")
    return (url.scheme + "://" + url.netloc + url.path).rstrip("/")


# ---------------------------------------------------------------------------
# pending links
# ---------------------------------------------------------------------------

def _load(state_dir, now):
    payload = users._read_json(users._state(state_dir) / STORE_FILE)
    rows = payload.get("links") if isinstance(payload, dict) else None
    links = {}
    for digest, row in (rows.items() if isinstance(rows, dict) else ()):
        if (isinstance(digest, str) and len(digest) == 64 and isinstance(row, dict)
                and isinstance(row.get("email"), str)
                and isinstance(row.get("expires_at"), (int, float)) and row["expires_at"] > now):
            links[digest] = row
    return links


def _save(state_dir, links):
    users._atomic_write(users._state(state_dir) / STORE_FILE,
                        users._dump({"version": 1, "links": links}), mode=0o600)


def pending(state_dir=None):
    """How many unexpired links are waiting to be opened."""
    with _LOCK:
        return len(_load(state_dir, time.time()))


def request_link(email, *, state_dir=None, base_url, allow_new=False, attach_to=None,
                 mailer=None, now=None):
    """Mail a one-time sign-in link to an address. Returns True when a
    message was sent and False when nothing was sent because no account
    uses the address and new accounts are closed (the caller answers both
    the same way, so the reply does not reveal who has an account).
    Raises MailError when the message could not be sent."""
    wanted = users.normalize_email(email)
    if not available(state_dir):
        raise MailError("email sign-in is not set up on this HELIX")
    if attach_to is None and not allow_new and users.email_account(wanted, state_dir=state_dir) is None:
        return False
    current = time.time() if now is None else float(now)
    token = secrets.token_urlsafe(32)
    digest = users._token_digest(token)
    row = {"email": wanted, "created_at": int(current), "expires_at": int(current) + LINK_TTL_SECONDS}
    if attach_to is not None:
        row["account"] = str(attach_to)
    with _LOCK:
        links = _load(state_dir, current)
        mine = sorted((item["created_at"], key) for key, item in links.items() if item["email"] == wanted)
        while len(mine) >= MAX_PENDING_PER_EMAIL:
            links.pop(mine.pop(0)[1], None)
        while len(links) >= MAX_PENDING:
            links.pop(min(links.items(), key=lambda item: item[1]["created_at"])[0], None)
        links[digest] = row
        _save(state_dir, links)
    link = base_url.rstrip("/") + "/?magic=" + token
    minutes = LINK_TTL_SECONDS // 60
    body = ("Open this link to sign in to HELIX:\n\n" + link + "\n\n"
            "It works once and stops working after " + str(minutes) + " minutes.\n"
            "If you did not ask for it, you can ignore this email.\n")
    try:
        (mailer or send)(wanted, "Your HELIX sign-in link", body, state_dir=state_dir)
    except Exception:
        with _LOCK:
            links = _load(state_dir, current)
            if links.pop(digest, None) is not None:
                _save(state_dir, links)
        raise
    users._audit(users._state(state_dir), "magic_link_sent",
                 {"domain": wanted.rsplit("@", 1)[1], "attach": attach_to is not None})
    return True


def redeem(token, *, state_dir=None, allow_new=False, remote=None, now=None):
    """Trade a link's token for a session (login()'s shape plus "created").
    The token is removed whether or not the sign-in then succeeds, so a link
    never works twice. Raises ValueError(INVALID_LINK) for an unknown, used
    or expired token and ValueError with a safe reason when the account side
    refuses (new accounts closed, account store full)."""
    if not isinstance(token, str) or not users.TOKEN_MIN_CHARS <= len(token) <= users.TOKEN_MAX_CHARS:
        raise ValueError(INVALID_LINK)
    current = time.time() if now is None else float(now)
    with _LOCK:
        links = _load(state_dir, current)
        row = links.pop(users._token_digest(token), None)
        if row is None:
            raise ValueError(INVALID_LINK)
        _save(state_dir, links)
    return users.sign_in_with_email(row["email"], state_dir=state_dir, allow_new=allow_new,
                                    attach_to=row.get("account"), remote=remote)
