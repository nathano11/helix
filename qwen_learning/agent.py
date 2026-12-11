"""The agent layer: long-term goals, recorded actions, and the
sandbox surfaces (HTTP, files, browser, and the local Linux env via
WSL/ssh) - all bounded, all logged, nothing silent.

The agent contract: every action is recorded with its outcome and cost;
goals persist and advance in bounded rounds; file creation goes through
the bundled office libraries; environment commands run under the
configured shell with hard time and output caps.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "agent-v1"
MAX_GOALS = 64
MAX_HTTP_BYTES = 1 << 20
MAX_ENV_SECONDS = 30
MAX_ENV_OUTPUT = 32768


class GoalStore:
    """Persistent long-term goals with bounded advancement."""

    def __init__(self, state_dir: Path):
        self.path = state_dir / "goals.json"

    def _load(self) -> dict:
        if not self.path.is_file():
            return {"version": VERSION, "goals": []}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) and isinstance(payload.get("goals"), list)             else {"version": VERSION, "goals": []}

    def _save(self, payload) -> None:
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True),
                             encoding="utf-8")

    def create(self, objective: str, max_rounds: int = 8) -> dict:
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("goal objectives must be non-empty strings")
        max_rounds = max(1, min(int(max_rounds), 64))
        payload = self._load()
        if len(payload["goals"]) >= MAX_GOALS:
            raise ValueError(f"at most {MAX_GOALS} goals")
        goal = {"id": f"goal-{int(time.time() * 1000)}", "objective": objective.strip(),
                "rounds": 0, "max_rounds": max_rounds, "status": "active",
                "created_at": int(time.time())}
        payload["goals"].append(goal)
        self._save(payload)
        return goal

    def list(self) -> dict:
        payload = self._load()
        return {"goals": payload["goals"],
                "active": [g for g in payload["goals"] if g["status"] == "active"]}

    def advance(self, goal_id: str, note: str = "") -> dict:
        payload = self._load()
        for goal in payload["goals"]:
            if goal["id"] != goal_id:
                continue
            if goal["status"] != "active":
                raise ValueError("only active goals advance")
            goal["rounds"] += 1
            goal["last_note"] = note[:500]
            if goal["rounds"] >= goal["max_rounds"]:
                goal["status"] = "completed"
            self._save(payload)
            return goal
        raise ValueError("goal not found")

    def complete(self, goal_id: str, note: str = "") -> dict:
        payload = self._load()
        for goal in payload["goals"]:
            if goal["id"] == goal_id:
                goal["status"] = "completed"
                goal["last_note"] = note[:500]
                self._save(payload)
                return goal
        raise ValueError("goal not found")


class ActionLog:
    """Every agent action is recorded: nothing silent, nothing unlogged."""

    def __init__(self, state_dir: Path):
        self.path = state_dir / "agent-actions.jsonl"

    def record(self, action: str, args: dict, outcome: str, detail: str,
               elapsed_ms: float) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"action": str(action)[:80],
                 "args": args if isinstance(args, dict) else {},
                 "outcome": "ok" if outcome == "ok" else "error",
                 "detail": str(detail)[:2000],
                 "elapsed_ms": round(float(elapsed_ms), 2),
                 "at": int(time.time())}
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, separators=(",", ":"), default=str) + "\n")
        return entry

    def recent(self, limit: int = 64) -> dict:
        if not self.path.is_file():
            return {"actions": []}
        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        out = []
        for line in lines[-max(1, int(limit)):]:
            text = line.strip()
            if not text:
                continue
            try:
                item = json.loads(text)
            except ValueError:
                continue
            if isinstance(item, dict):
                out.append(item)
        return {"actions": out}


def http_request(url: str, method: str = "GET", headers: dict | None = None,
                 body: str = "", timeout: int = 20) -> dict:
    """Bounded outbound HTTP; the agent's own network surface."""
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ValueError("url must be http(s)")
    if method not in {"GET", "POST"}:
        raise ValueError("method must be GET or POST")
    started = time.perf_counter()
    request = urllib.request.Request(url, data=body.encode() if body else None,
                                     method=method)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=min(timeout, 60)) as response:
            data = response.read(MAX_HTTP_BYTES)
            truncated = len(data) >= MAX_HTTP_BYTES
            return {"status": response.status,
                    "content_type": response.headers.get("Content-Type", ""),
                    "body": data[:MAX_HTTP_BYTES].decode("utf-8", "replace"),
                    "truncated": truncated,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)}
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "error": str(exc.reason),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"status": 0, "error": str(exc),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)}


def make_file(kind: str, path: str, spec: dict) -> dict:
    """Create xlsx/pdf/docx files from a JSON spec via the bundled libs."""
    target = Path(path)
    if kind == "xlsx":
        from openpyxl import Workbook
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = spec.get("sheet", "Sheet1")
        for row in spec.get("rows", []):
            sheet.append(list(row))
        workbook.save(target)
    elif kind == "pdf":
        lines = [str(line)[:120] for line in spec.get("lines", [])]
        try:
            from reportlab.pdfgen import canvas
            pdf = canvas.Canvas(str(target))
            y = 780
            for text in lines:
                pdf.drawString(60, y, text)
                y -= 18
                if y < 60:
                    pdf.showPage()
                    y = 780
            pdf.save()
        except ImportError:
            # Zero-dependency minimal valid PDF 1.4 fallback when reportlab is not installed
            def _esc(s: str) -> str:
                return s.encode("latin-1", "replace").decode("latin-1").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

            pages: list[list[str]] = [lines[i : i + 40] for i in range(0, max(1, len(lines)), 40)]
            objects: list[bytes] = []
            page_ids: list[int] = []
            # 1: Catalog, 2: Pages, 3: Helvetica Font; pages start at object 4 (pairs of page + content)
            for idx, page_lines in enumerate(pages):
                p_id = 4 + 2 * idx
                c_id = p_id + 1
                page_ids.append(p_id)
                cmds = ["BT", "/F1 12 Tf", "60 780 Td", "18 TL"]
                for i_l, text in enumerate(page_lines):
                    cmds.append(f"({_esc(text)}) Tj" if i_l == 0 else f"T* ({_esc(text)}) Tj")
                cmds.append("ET")
                stream_b = ("\n".join(cmds) + "\n").encode("latin-1")
                objects.append(
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {c_id} 0 R >>".encode("ascii")
                )
                objects.append(
                    f"<< /Length {len(stream_b)} >>\nstream\n".encode("ascii") + stream_b + b"endstream"
                )
            kids = " ".join(f"{pid} 0 R" for pid in page_ids)
            all_objs = [
                b"<< /Type /Catalog /Pages 2 0 R >>",
                f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii"),
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            ] + objects
            buf = bytearray(b"%PDF-1.4\n")
            offsets = [0]
            for obj_id, body in enumerate(all_objs, start=1):
                offsets.append(len(buf))
                buf.extend(f"{obj_id} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
            xref_pos = len(buf)
            buf.extend(f"xref\n0 {len(all_objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
            for off in offsets[1:]:
                buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
            buf.extend(
                f"trailer\n<< /Size {len(all_objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
            )
            target.write_bytes(bytes(buf))
    elif kind == "docx":
        from docx import Document
        document = Document()
        document.add_heading(str(spec.get("title", "")), level=0)
        for line in spec.get("lines", []):
            document.add_paragraph(str(line))
        document.save(target)
    else:
        raise ValueError("kind must be xlsx, pdf or docx")
    return {"kind": kind, "path": str(target), "bytes": target.stat().st_size}


def env_command(command: str, shell: str = "wsl") -> dict:
    """A bounded command in the agent's local Linux environment."""
    if not isinstance(command, str) or not command.strip() or len(command) > 8000:
        raise ValueError("commands must be non-empty strings under 8000 characters")
    started = time.perf_counter()
    if shell == "wsl":
        runner = ["wsl", "-e", "bash", "-c", command]
    else:
        runner = ["bash", "-c", command]
    try:
        result = subprocess.run(runner, capture_output=True, text=True,
                                timeout=MAX_ENV_SECONDS)
        return {"exit_code": result.returncode,
                "stdout": result.stdout[:MAX_ENV_OUTPUT],
                "stderr": result.stderr[:MAX_ENV_OUTPUT],
                "elapsed_seconds": round(time.perf_counter() - started, 2)}
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "error": "timeout after " + str(MAX_ENV_SECONDS) + "s",
                "elapsed_seconds": round(time.perf_counter() - started, 2)}


def _public_web_search_fallback(query: str, timeout: int = 15) -> list[dict]:
    """Non-CAPTCHA public JSON search fallback (Wikipedia API + DuckDuckGo Instant Answer)."""
    import urllib.parse
    out: list[dict] = []
    seen_urls: set[str] = set()
    # 1. DuckDuckGo Instant Answer JSON API (no CAPTCHA, public structured JSON)
    try:
        ddg_url = (
            "https://api.duckduckgo.com/?q="
            + urllib.parse.quote(query[:300])
            + "&format=json&no_html=1&skip_disambig=1"
        )
        res = http_request(ddg_url, timeout=min(timeout, 12))
        if res.get("status") == 200 and res.get("body"):
            data = json.loads(res["body"])
            if isinstance(data, dict):
                if data.get("AbstractText") and data.get("AbstractURL"):
                    u = str(data["AbstractURL"])[:500]
                    seen_urls.add(u)
                    out.append({
                        "title": str(data.get("Heading") or query)[:200],
                        "url": u,
                        "snippet": str(data["AbstractText"])[:300],
                    })
                for topic in (data.get("RelatedTopics") or [])[:8]:
                    if isinstance(topic, dict) and topic.get("FirstURL") and topic.get("Text"):
                        u = str(topic["FirstURL"])[:500]
                        if u not in seen_urls:
                            seen_urls.add(u)
                            out.append({
                                "title": str(topic["Text"]).split(" - ", 1)[0][:200],
                                "url": u,
                                "snippet": str(topic["Text"])[:300],
                            })
    except Exception:
        pass
    # 2. Wikipedia Search JSON API (reliable, zero CAPTCHA)
    try:
        wiki_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srlimit=8"
            "&utf8=1&format=json&srsearch="
            + urllib.parse.quote(query[:300])
        )
        res = http_request(wiki_url, timeout=min(timeout, 12))
        if res.get("status") == 200 and res.get("body"):
            data = json.loads(res["body"])
            hits = ((data.get("query") or {}).get("search") or []) if isinstance(data, dict) else []
            import re as _re_w
            for item in hits[:8]:
                if not isinstance(item, dict) or not item.get("title"):
                    continue
                title = str(item["title"])[:200]
                u = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                if u in seen_urls:
                    continue
                seen_urls.add(u)
                snip = _re_w.sub(r"<[^>]+>", "", str(item.get("snippet") or ""))[:300]
                out.append({"title": title, "url": u, "snippet": snip})
    except Exception:
        pass
    return out[:12]


def search(query: str, searxng_url: str | None = None,
           timeout: int = 20) -> dict:
    """Search through a SearXNG instance (the Spark runs one locally);
    if SearXNG engines return empty (e.g. rate-limit/CAPTCHA), retries with
    non-CAPTCHA SearXNG engines and falls back cleanly to public JSON APIs.
    Degrades honestly: never fakes results and never crashes the caller."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("search needs a non-empty query")
    import os
    import urllib.parse
    base = (searxng_url or os.environ.get("HELIX_SEARXNG_URL")
            or "http://192.168.68.68:8080")
    base = base.rstrip("/")
    q_enc = urllib.parse.quote(query[:500])

    def _query_searx(extra: str = "") -> tuple[dict, list[dict]]:
        url = base + "/search?q=" + q_enc + "&format=json" + extra
        res = http_request(url, timeout=timeout)
        if res.get("status") != 200:
            return res, []
        try:
            payload = json.loads(res["body"])
        except ValueError:
            return {"status": res.get("status"), "error": "non-JSON SearXNG response"}, []
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            return res, []
        summary = [{"title": (item.get("title") or "")[:200],
                    "url": (item.get("url") or "")[:500],
                    "snippet": (item.get("content") or item.get("snippet") or "")[:300]}
                   for item in results[:16] if isinstance(item, dict)]
        return res, summary

    result, summary = _query_searx()
    if result.get("status") == 200 and summary:
        return {"status": 200, "results": summary, "count": len(summary), "engine": base}
    # Retry SearXNG with reliable non-CAPTCHA engines if default engines returned 0 results
    if result.get("status") == 200 and not summary:
        retry_res, retry_summary = _query_searx("&engines=wikipedia,bing,brave,qwant,mojeek,arxiv,github")
        if retry_summary:
            return {"status": 200, "results": retry_summary, "count": len(retry_summary),
                    "engine": base + " (multi-engine)"}
    # Public JSON fallback ONLY when no explicit test URL was forced or SearXNG returned 0 hits
    if searxng_url is None:
        fallback = _public_web_search_fallback(query, timeout=min(timeout, 15))
        if fallback:
            return {"status": 200, "results": fallback, "count": len(fallback),
                    "engine": "public_json_fallback (wikipedia+ddg_api)",
                    "note": "SearXNG returned 0 results; fulfilled via public JSON search APIs"}
    if result.get("status") != 200:
        return {"status": result.get("status"), "error": result.get("error"),
                "note": "SearXNG unreachable; the search action stays configurable"}
    if result.get("error"):
        return {"status": result.get("status"), "error": result["error"]}
    return {"status": result.get("status"), "results": [], "count": 0, "engine": base}


VISION_PROMPT = "What do you see in this frame?"
DEFAULT_VISION_SOURCE = "http://127.0.0.1:18050/snapshot"
MAX_FRAME_BYTES = 8 << 20  # 8 MiB


def observe(source_url: str | None = None) -> dict:
    """The organism's eyes: fetch one camera frame and turn it into a
    vision payload for the /api/vision endpoint.

    Verified live on the Spark (2026-12-05): the ring/attention service
    is a FastAPI app on 0.0.0.0:18050 whose GET /snapshot returns a
    JPEG (1280x720, ~62 KB, content-type image/jpeg); /status and
    /events are JSON. HELIX_VISION_SOURCE_URL overrides the source.
    Fetch-only by contract: no camera control, no credentials, local or
    LAN hosts only, hard 8 MiB cap, and every failure is reported
    honestly in the result (never a crash). The returned base64 feeds
    /api/vision images directly, so the model answers what it sees."""
    import base64
    import os
    import urllib.parse
    if source_url is not None and not isinstance(source_url, str):
        return {"status": 0, "error": "vision source URL must be a string"}
    url = (source_url or "").strip() or os.environ.get("HELIX_VISION_SOURCE_URL") or DEFAULT_VISION_SOURCE
    if not isinstance(url, str) or len(url) > 500:
        return {"status": 0, "error": "vision source URL must be a string under 500 characters"}
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return {"status": 0, "error": "unparseable vision source URL"}
    if parsed.scheme != "http":
        return {"status": 0, "error": "vision source must be plain http"}
    if parsed.username or parsed.password:
        return {"status": 0, "error": "vision source must not carry credentials"}
    host = (parsed.hostname or "").lower()
    private = (host in ("127.0.0.1", "localhost", "::1")
               or host.startswith(("192.168.", "10."))
               or (host.startswith("172.") and len(host.split(".")) == 4
                   and 16 <= int(host.split(".")[1]) <= 31))
    if not private:
        return {"status": 0, "error": "vision source must be a local or LAN host"}
    try:
        request = urllib.request.Request(url, headers={"Accept": "image/*"})
        with urllib.request.urlopen(request, timeout=15) as response:
            content_type = response.headers.get("Content-Type", "")
            if not content_type.startswith("image/"):
                return {"status": 0, "error": f"vision source returned {content_type or 'no'} content type"}
            raw = response.read(MAX_FRAME_BYTES + 1)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return {"status": 0, "error": "vision source unreachable: " + str(exc)[:160],
                "note": "the observe action stays configurable"}
    if len(raw) > MAX_FRAME_BYTES:
        return {"status": 0, "error": "vision frame exceeds the 8 MiB cap"}
    try:
        from .vision import image_payload
        parts = image_payload(raw, VISION_PROMPT)
    except (ValueError, OSError) as exc:
        return {"status": 0, "error": "frame is not a readable image: " + str(exc)[:160]}
    return {"status": 200, "source": url, "bytes": len(raw),
            "content_type": content_type, "width": None, "height": None,
            "base64": base64.b64encode(raw).decode(),
            "parts": parts,
            "use": "feed base64 into /api/vision images to let the model describe the frame"}


MAX_PAGE_TEXT = 5000
_HIDDEN_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "head", "iframe"})
_BLOCK_TAGS = frozenset({"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section",
                         "article", "header", "footer", "blockquote", "pre", "table", "ul", "ol", "dd", "dt"})


def page_text(markup: str, limit: int = MAX_PAGE_TEXT) -> str:
    """The words a person would read on a page: scripts, styles and markup
    removed, one line per block, at most `limit` characters."""
    from html.parser import HTMLParser

    class Reader(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.parts, self.hidden, self.size = [], 0, 0
            self.pre = 0 if "<" in markup else 1  # a plain-text document keeps its own lines

        def handle_starttag(self, tag, attrs):
            if tag in _HIDDEN_TAGS:
                self.hidden += 1
            elif tag in _BLOCK_TAGS:
                self.parts.append("\n")
                self.pre += tag == "pre"

        def handle_endtag(self, tag):
            if tag in _HIDDEN_TAGS:
                self.hidden = max(0, self.hidden - 1)
            elif tag in _BLOCK_TAGS:
                self.parts.append("\n")
                if tag == "pre":
                    self.pre = max(0, self.pre - 1)

        def handle_data(self, data):
            if not self.hidden and self.size < limit * 2:
                # A line break in running text is only a space to a reader;
                # inside <pre> it is a real line.
                self.parts.append(data if self.pre else data.replace("\r", " ").replace("\n", " "))
                self.size += len(data)

    reader = Reader()
    try:
        reader.feed(markup[:MAX_HTTP_BYTES])
        reader.close()
    except Exception:  # noqa: BLE001 - broken markup still yields what was read
        pass
    lines = (" ".join(line.split()) for line in "".join(reader.parts).split("\n"))
    return "\n".join(line for line in lines if line)[:limit]


def browse(url: str) -> dict:
    """The little browser: fetch a page and return its title, the text a
    person would read, and its links."""
    result = http_request(url)
    if result.get("status") not in (200,):
        return result
    text = result.get("body", "")
    title = ""
    opened = text.find("<title")
    if opened >= 0:
        start = text.find(">", opened) + 1
        closed = text.find("</title>", start)
        if start > 0 and closed >= 0:
            title = " ".join(text[start:closed].split())[:200]
    links = []
    cursor = 0
    while True:
        found = text.find('href="', cursor)
        if found < 0:
            break
        end = text.find('"', found + 6)
        if end < 0:
            break
        link = text[found + 6:end][:300]
        if link.startswith(("http", "/", "./", "../")):
            links.append(link)
        cursor = end
    return {"status": result["status"], "title": title, "text": page_text(text),
            "links": links[:64], "elapsed_ms": result.get("elapsed_ms")}
