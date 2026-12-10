"""Model-callable Context Library tools: create sections, write/update books, list, and recall.

Shares the exact on-disk atomic layout of `service.py` (`context_library/index.json` +
`context_library/blobs/{id}.txt`) so every section or book written by HELIX immediately
appears in the user's Context Library UI and every recall strictly respects the user's
active Library ON/OFF & section/book selection.

Zero top-level heavy imports (pure Python stdlib).
"""
from __future__ import annotations

import math
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any

_SECTION_ID_RE = re.compile(r"^(?:default|[0-9a-f]{16})$")
_LIB_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]{2,}")
_LIBRARY_LOCK = threading.Lock()

MAX_BOOK_BYTES = 2 * 1024 * 1024  # 2 MiB per model-written book
MAX_RECALL_CHARS_CAP = 128_000
DEFAULT_RECALL_CHARS = 20_000


def _sanitize_section_name(raw: Any) -> str:
    text = re.sub(r"\s+", " ", str(raw or "").strip())
    if not text:
        raise ValueError("Section name cannot be empty")
    if len(text) > 80:
        text = text[:80].strip()
    return text


def _sanitize_book_path(path_raw: Any, name_raw: Any = None) -> tuple[str, str]:
    raw = str(path_raw or name_raw or "").strip().replace("\\", "/")
    raw = raw.lstrip("/")
    parts = [p.strip() for p in raw.split("/") if p.strip() not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError("Invalid book path: path traversal or empty path is not allowed")
    cleaned_parts = []
    for part in parts:
        safe = re.sub(r'[<>:"|?*\x00-\x1f]', "_", part).strip()
        if not safe or safe in (".", ".."):
            raise ValueError(f"Invalid path segment: {part!r}")
        cleaned_parts.append(safe[:120])
    rel_path = "/".join(cleaned_parts)[:240]
    name = str(name_raw or cleaned_parts[-1]).strip()[:120] or cleaned_parts[-1]
    return rel_path, name


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _guess_mime_and_kind(rel_path: str) -> tuple[str, str]:
    ext = Path(rel_path).suffix.lower()
    if ext in (".md", ".markdown"):
        return "text/markdown", "text"
    if ext == ".json":
        return "application/json", "text"
    if ext in (".py", ".js", ".ts", ".c", ".cpp", ".h", ".cu", ".ptx", ".sgl", ".sh", ".ps1", ".yaml", ".yml", ".toml", ".html", ".css", ".sql"):
        return "text/plain", "code"
    return "text/plain", "text"


def resolve_context_library_dir(state_dir: str | Path | None, user: str | None = None) -> Path | None:
    """Resolve the exact `context_library` folder matching `service.py._context_library_dir`."""
    if state_dir is None:
        return None
    base = Path(state_dir)
    if user and isinstance(user, str) and user.strip():
        try:
            from . import users as _users

            u_dir = _users.user_chat_dir(base, user.strip())
            if u_dir is not None:
                return Path(u_dir) / "context_library"
        except Exception:  # noqa: BLE001 - fall back to shared state_dir if user lookup unavailable
            pass
    return base / "context_library"


def _default_section(created_at: float = 0.0) -> dict[str, Any]:
    return {"id": "default", "name": "General", "created_at": float(created_at or 0.0)}


def _read_index(lib_dir: Path) -> dict[str, Any]:
    import json

    index_path = lib_dir / "index.json"
    if not index_path.is_file():
        return {
            "version": 2,
            "updated_at": 0.0,
            "active_selection": "all",
            "sections": [_default_section(0.0)],
            "files": [],
        }
    try:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {
            "version": 2,
            "updated_at": 0.0,
            "active_selection": "all",
            "sections": [_default_section(0.0)],
            "files": [],
        }
    updated_at = float(raw.get("updated_at") or 0.0) if isinstance(raw, dict) else 0.0
    raw_sections = raw.get("sections") if isinstance(raw, dict) and isinstance(raw.get("sections"), list) else []
    sections: list[dict[str, Any]] = []
    seen_sec_ids: set[str] = set()
    for sec in raw_sections:
        if not isinstance(sec, dict):
            continue
        sid = sec.get("id")
        if not isinstance(sid, str) or not _SECTION_ID_RE.fullmatch(sid) or sid in seen_sec_ids:
            continue
        sname = str(sec.get("name") or "").strip()[:80]
        if not sname:
            sname = "General" if sid == "default" else f"Section {sid[:6]}"
        seen_sec_ids.add(sid)
        sections.append({
            "id": sid,
            "name": sname,
            "created_at": float(sec.get("created_at") or updated_at or 0.0),
        })
    if not sections:
        sections.append(_default_section(updated_at))
        seen_sec_ids.add("default")
    fallback_sec_id = "default" if "default" in seen_sec_ids else sections[0]["id"]

    raw_files = raw.get("files") if isinstance(raw, dict) and isinstance(raw.get("files"), list) else []
    cleaned: list[dict[str, Any]] = []
    for item in raw_files:
        if not isinstance(item, dict):
            continue
        item_id = item.get("id")
        if not isinstance(item_id, str) or not _LIB_ID_RE.fullmatch(item_id):
            continue
        sec_id = item.get("section_id")
        if not isinstance(sec_id, str) or sec_id not in seen_sec_ids:
            sec_id = fallback_sec_id
        inc = item.get("included")
        included = bool(inc) if type(inc) is bool else True
        cleaned.append({
            "id": item_id,
            "section_id": sec_id,
            "name": str(item.get("name") or "")[:120],
            "path": str(item.get("path") or item.get("name") or "")[:240],
            "mime_type": str(item.get("mime_type") or "text/plain")[:120],
            "kind": str(item.get("kind") or "text")[:24],
            "included": included,
            "bytes": max(0, int(item.get("bytes") or 0)),
            "chars": max(0, int(item.get("chars") or 0)),
            "estimated_tokens": max(0, int(item.get("estimated_tokens") or 0)),
            "uploaded_at": float(item.get("uploaded_at") or 0.0),
        })
    raw_sel = raw.get("active_selection") if isinstance(raw, dict) else None
    if raw_sel in ("none", "all") or (isinstance(raw_sel, str) and raw_sel in seen_sec_ids):
        active_selection = raw_sel
    else:
        active_selection = "all"
    return {
        "version": 2,
        "updated_at": updated_at,
        "active_selection": active_selection,
        "sections": sections,
        "files": cleaned,
    }


def _write_index(lib_dir: Path, index: dict[str, Any]) -> None:
    import json

    lib_dir.mkdir(parents=True, exist_ok=True)
    index_path = lib_dir / "index.json"
    tmp_path = lib_dir / f"index.json.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, index_path)


def _active_files(index: dict[str, Any]) -> list[dict[str, Any]]:
    sel = index.get("active_selection", "all")
    if sel == "none":
        return []
    files = index.get("files") or []
    if sel == "all":
        return [f for f in files if f.get("included", True)]
    return [f for f in files if f.get("section_id") == sel and f.get("included", True)]


def _find_section(index: dict[str, Any], *, section_id: str | None = None, section_name: str | None = None) -> dict[str, Any] | None:
    if section_id:
        for sec in index["sections"]:
            if sec["id"] == section_id:
                return sec
    if section_name:
        low = section_name.strip().lower()
        for sec in index["sections"]:
            if sec["name"].strip().lower() == low or sec["id"] == section_name.strip():
                return sec
    return None


def library_list(
    state_dir: str | Path | None,
    *,
    user: str | None = None,
    section: str | None = None,
    include_inactive: bool = True,
) -> dict[str, Any]:
    """List sections and books in the user's Context Library."""
    lib_dir = resolve_context_library_dir(state_dir, user=user)
    if lib_dir is None:
        return {"error": "context library requires a writable state directory"}
    with _LIBRARY_LOCK:
        index = _read_index(lib_dir)
    active_sel = index["active_selection"]
    sec_names = {s["id"]: s["name"] for s in index["sections"]}
    active_ids = {f["id"] for f in _active_files(index)}
    filter_sec = _find_section(index, section_name=section) if section else None
    if section and filter_sec is None:
        return {"error": f"section not found: {section!r}", "sections": [s["name"] for s in index["sections"]]}

    sections_out = []
    for sec in index["sections"]:
        if filter_sec is not None and sec["id"] != filter_sec["id"]:
            continue
        sec_books = [
            f for f in index["files"]
            if f["section_id"] == sec["id"] and (include_inactive or f["id"] in active_ids)
        ]
        sec_books.sort(key=lambda b: (b["path"], b["id"]))
        sections_out.append({
            "id": sec["id"],
            "name": sec["name"],
            "selected": (active_sel == "all" or active_sel == sec["id"]),
            "book_count": len(sec_books),
            "estimated_tokens": sum(b["estimated_tokens"] for b in sec_books),
            "books": [
                {
                    "id": b["id"],
                    "path": b["path"],
                    "name": b["name"],
                    "included": b["included"],
                    "active": b["id"] in active_ids,
                    "estimated_tokens": b["estimated_tokens"],
                    "bytes": b["bytes"],
                    "section_name": sec_names.get(b["section_id"], "General"),
                }
                for b in sec_books
            ],
        })
    return {
        "ok": True,
        "library_enabled": active_sel != "none",
        "active_selection": active_sel,
        "section_count": len(index["sections"]),
        "total_books": len(index["files"]),
        "active_books": len(active_ids),
        "sections": sections_out,
    }


def library_create_section(
    state_dir: str | Path | None,
    *,
    name: str,
    user: str | None = None,
    select: bool = False,
) -> dict[str, Any]:
    """Create a named section in the user's Context Library (idempotent on name)."""
    lib_dir = resolve_context_library_dir(state_dir, user=user)
    if lib_dir is None:
        return {"error": "context library requires a writable state directory"}
    clean_name = _sanitize_section_name(name)
    now = round(time.time(), 3)
    with _LIBRARY_LOCK:
        index = _read_index(lib_dir)
        existing = _find_section(index, section_name=clean_name)
        created = False
        if existing is not None:
            sec = existing
        else:
            sec = {"id": secrets.token_hex(8), "name": clean_name, "created_at": now}
            index["sections"].append(sec)
            created = True
        if select:
            index["active_selection"] = sec["id"]
        if created or select:
            index["updated_at"] = now
            _write_index(lib_dir, index)
        active_sel = index["active_selection"]
    return {
        "ok": True,
        "created": created,
        "section": sec,
        "active_selection": active_sel,
    }


def library_write_book(
    state_dir: str | Path | None,
    *,
    path: str,
    content: str,
    user: str | None = None,
    section_name: str | None = None,
    section_id: str | None = None,
    mode: str = "replace",
    included: bool = True,
    name: str | None = None,
) -> dict[str, Any]:
    """Write, update, or append a book into a Context Library section (auto-creating section if named)."""
    lib_dir = resolve_context_library_dir(state_dir, user=user)
    if lib_dir is None:
        return {"error": "context library requires a writable state directory"}
    if not isinstance(content, str):
        return {"error": "content must be a string"}
    mode_norm = str(mode or "replace").strip().lower()
    if mode_norm not in ("replace", "append"):
        return {"error": "mode must be 'replace' or 'append'"}
    rel_path, display_name = _sanitize_book_path(path, name)
    clean_sec_name = _sanitize_section_name(section_name) if section_name else None
    if section_id is not None and (not isinstance(section_id, str) or not _SECTION_ID_RE.fullmatch(section_id)):
        return {"error": "invalid section_id"}

    now = round(time.time(), 3)
    blobs_dir = lib_dir / "blobs"
    with _LIBRARY_LOCK:
        blobs_dir.mkdir(parents=True, exist_ok=True)
        blobs_root = blobs_dir.resolve()
        index = _read_index(lib_dir)

        target_sec = None
        section_created = False
        if section_id is not None:
            target_sec = _find_section(index, section_id=section_id)
            if target_sec is None:
                return {"error": f"section_id not found: {section_id!r}"}
        elif clean_sec_name is not None:
            target_sec = _find_section(index, section_name=clean_sec_name)
            if target_sec is None:
                target_sec = {"id": secrets.token_hex(8), "name": clean_sec_name, "created_at": now}
                index["sections"].append(target_sec)
                section_created = True
        else:
            target_sec = _find_section(index, section_id="default") or index["sections"][0]

        sec_id = target_sec["id"]
        existing = next(
            (f for f in index["files"] if f["section_id"] == sec_id and f["path"] == rel_path),
            None,
        )
        file_id = existing["id"] if existing is not None else secrets.token_hex(8)
        blob_path = blobs_dir / f"{file_id}.txt"
        if blob_path.resolve().parent != blobs_root:
            return {"error": "unsafe blob storage path"}

        final_text = content.replace("\r\n", "\n").replace("\r", "\n")
        if mode_norm == "append" and existing is not None and blob_path.is_file():
            try:
                prev_text = blob_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                prev_text = ""
            if prev_text and not prev_text.endswith("\n") and final_text and not final_text.startswith("\n"):
                final_text = prev_text + "\n" + final_text
            else:
                final_text = prev_text + final_text

        encoded = final_text.encode("utf-8")
        if len(encoded) > MAX_BOOK_BYTES:
            return {"error": f"book content exceeds {MAX_BOOK_BYTES} byte limit ({len(encoded)} bytes)"}

        tmp_blob = blobs_dir / f"{file_id}.tmp.{os.getpid()}.{threading.get_ident()}"
        tmp_blob.write_bytes(encoded)
        os.replace(tmp_blob, blob_path)

        mime_type, kind = _guess_mime_and_kind(rel_path)
        record = {
            "id": file_id,
            "section_id": sec_id,
            "name": display_name,
            "path": rel_path,
            "mime_type": mime_type,
            "kind": kind,
            "included": bool(included),
            "bytes": len(encoded),
            "chars": len(final_text),
            "estimated_tokens": _estimate_tokens(final_text),
            "uploaded_at": now,
        }
        updated = existing is not None
        if updated:
            index["files"] = [record if (f["id"] == file_id) else f for f in index["files"]]
        else:
            index["files"].append(record)
        index["files"].sort(key=lambda f: (f["path"], f["id"]))
        index["updated_at"] = now
        _write_index(lib_dir, index)
        active_sel = index["active_selection"]

    return {
        "ok": True,
        "action": "updated" if updated else "created",
        "mode": mode_norm,
        "section_created": section_created,
        "section": target_sec,
        "book": {**record, "section_name": target_sec["name"]},
        "active_selection": active_sel,
        "library_enabled": active_sel != "none",
    }


def _tokenize_for_recall(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text)]


def _split_book_chunks(text: str, *, chunk_chars: int = 1200) -> list[str]:
    if len(text) <= chunk_chars:
        return [text] if text.strip() else []
    paragraphs = re.split(r"\n{2,}", text)
    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for para in paragraphs:
        p = para.strip()
        if not p:
            continue
        if len(p) > chunk_chars:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, cur_len = [], 0
            for start in range(0, len(p), chunk_chars):
                piece = p[start : start + chunk_chars].strip()
                if piece:
                    chunks.append(piece)
            continue
        if cur_len + len(p) + 2 > chunk_chars and buf:
            chunks.append("\n\n".join(buf))
            buf, cur_len = [p], len(p)
        else:
            buf.append(p)
            cur_len += len(p) + 2
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _rank_chunks_12plus1(
    chunks: list[tuple[dict[str, Any], int, str]],
    query_tokens: list[str],
    *,
    max_hits: int,
) -> list[dict[str, Any]]:
    """Rank chunks using TF-IDF query overlap + SIGIL 12+1 outlier salience bonus."""
    if not chunks:
        return []
    n_docs = len(chunks)
    doc_toks: list[list[str]] = [_tokenize_for_recall(txt) for _, _, txt in chunks]
    df: dict[str, int] = {}
    for toks in doc_toks:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}

    # Compute SIGIL 12+1 frame-outlier salience across every 13-chunk stride
    outlier_bonus: list[float] = [0.0] * n_docs
    for frame_start in range(0, n_docs, 13):
        frame_end = min(n_docs, frame_start + 13)
        if frame_end - frame_start < 2:
            continue
        vecs: list[dict[str, float]] = []
        centroid: dict[str, float] = {}
        f_len = float(frame_end - frame_start)
        for idx in range(frame_start, frame_end):
            tf: dict[str, float] = {}
            for tok in doc_toks[idx]:
                tf[tok] = tf.get(tok, 0.0) + 1.0
            norm = math.sqrt(sum((v * idf.get(k, 1.0)) ** 2 for k, v in tf.items())) or 1.0
            nv = {k: (v * idf.get(k, 1.0)) / norm for k, v in tf.items()}
            vecs.append(nv)
            for k, val in nv.items():
                centroid[k] = centroid.get(k, 0.0) + val / f_len
        c_norm2 = sum(v * v for v in centroid.values())
        best_local = 0
        best_dist2 = -1.0
        for local_i, nv in enumerate(vecs):
            dot = sum(val * centroid.get(k, 0.0) for k, val in nv.items())
            n_norm2 = sum(val * val for val in nv.values())
            dist2 = max(0.0, n_norm2 - 2.0 * dot + c_norm2)
            if dist2 > best_dist2:
                best_dist2 = dist2
                best_local = local_i
        outlier_bonus[frame_start + best_local] = 0.25

    q_set = set(query_tokens)
    scored: list[tuple[float, int, dict[str, Any], int, str]] = []
    for idx, ((meta, chunk_idx, text), toks) in enumerate(zip(chunks, doc_toks)):
        path_toks = set(_tokenize_for_recall(f"{meta['path']} {meta['section_name']}"))
        if q_set:
            tf_counts: dict[str, int] = {}
            for tok in toks:
                if tok in q_set:
                    tf_counts[tok] = tf_counts.get(tok, 0) + 1
            score = 0.0
            for qt, cnt in tf_counts.items():
                score += idf.get(qt, 1.0) * (1.0 + math.log(cnt))
            # Boost direct filename/section matches
            for qt in q_set:
                if qt in path_toks:
                    score += 1.5 * idf.get(qt, 1.0)
            if score <= 0.0:
                continue
            score += outlier_bonus[idx]
        else:
            # No query: surface 12+1 frame outliers + book openings
            score = (1.0 if chunk_idx == 0 else 0.1) + outlier_bonus[idx] * 4.0
        scored.append((score, idx, meta, chunk_idx, text))

    scored.sort(key=lambda row: (-row[0], row[1]))
    results: list[dict[str, Any]] = []
    for score, idx, meta, chunk_idx, text in scored[:max_hits]:
        results.append({
            "book_id": meta["id"],
            "path": meta["path"],
            "section_id": meta["section_id"],
            "section_name": meta["section_name"],
            "chunk_index": chunk_idx,
            "is_12plus1_outlier": outlier_bonus[idx] > 0.0,
            "score": round(score, 4),
            "excerpt": text,
        })
    return results


def library_recall(
    state_dir: str | Path | None,
    *,
    user: str | None = None,
    query: str = "",
    section: str | None = None,
    book_id: str | None = None,
    path: str | None = None,
    max_chars: int = DEFAULT_RECALL_CHARS,
    max_hits: int = 8,
    offset_chars: int = 0,
    full_book: bool = False,
) -> dict[str, Any]:
    """Recall full passages or entire books from active items in the user's Context Library when Library is ON."""
    lib_dir = resolve_context_library_dir(state_dir, user=user)
    if lib_dir is None:
        return {"error": "context library requires a writable state directory"}
    char_budget = max(400, min(int(max_chars or DEFAULT_RECALL_CHARS), MAX_RECALL_CHARS_CAP))
    hit_limit = max(1, min(int(max_hits or 8), 24))
    start_offset = max(0, int(offset_chars or 0))

    with _LIBRARY_LOCK:
        index = _read_index(lib_dir)
        active_sel = index["active_selection"]
        if active_sel == "none":
            return {
                "ok": True,
                "library_enabled": False,
                "active_selection": "none",
                "hits": [],
                "message": "Context Library is turned off (active_selection='none'). Enable All or a section in the Library menu to recall items.",
            }
        sec_names = {s["id"]: s["name"] for s in index["sections"]}
        candidates = _active_files(index)
        if section:
            sec_obj = _find_section(index, section_name=section)
            if sec_obj is None:
                return {"error": f"section not found: {section!r}"}
            candidates = [f for f in candidates if f["section_id"] == sec_obj["id"]]
        if book_id:
            candidates = [f for f in candidates if f["id"] == str(book_id).strip()]
        if path:
            p_norm = str(path).strip().replace("\\", "/").lstrip("/").lower()
            candidates = [
                f for f in candidates
                if f["path"].lower() == p_norm or f["name"].lower() == p_norm or f["path"].lower().endswith("/" + p_norm)
            ]

        blobs_dir = lib_dir / "blobs"
        blobs_root = blobs_dir.resolve() if blobs_dir.is_dir() else None
        loaded_books: list[tuple[dict[str, Any], str]] = []
        for entry in sorted(candidates, key=lambda f: (sec_names.get(f["section_id"], ""), f["path"], f["id"])):
            if blobs_root is None:
                continue
            bp = blobs_dir / f"{entry['id']}.txt"
            try:
                if bp.resolve().parent != blobs_root or not bp.is_file():
                    continue
                text = bp.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            loaded_books.append(({**entry, "section_name": sec_names.get(entry["section_id"], "General")}, text))

    if not loaded_books:
        return {
            "ok": True,
            "library_enabled": True,
            "active_selection": active_sel,
            "matched_books": 0,
            "hits": [],
            "message": "No active included books matched the filter.",
        }

    # Always include complete active book title inventory so the model never loses track of filenames!
    book_catalog = [
        {
            "book_id": m["id"],
            "path": m["path"],
            "section_name": m["section_name"],
            "chars": len(t),
            "estimated_tokens": m["estimated_tokens"],
        }
        for m, t in loaded_books
    ]

    # Direct single-book read (or explicit full_book=True) -> return full paginated verbatim text + next_offset!
    q_text = str(query or "").strip()
    if ((book_id or path) and (not q_text or full_book) and len(loaded_books) == 1) or (full_book and len(loaded_books) == 1):
        meta, full_text = loaded_books[0]
        end_offset = min(len(full_text), start_offset + char_budget)
        excerpt = full_text[start_offset:end_offset]
        truncated = end_offset < len(full_text)
        return {
            "ok": True,
            "library_enabled": True,
            "active_selection": active_sel,
            "matched_books": 1,
            "books": book_catalog,
            "offset_chars": start_offset,
            "next_offset_chars": end_offset if truncated else None,
            "truncated": truncated,
            "total_chars": len(full_text),
            "hits": [{
                "book_id": meta["id"],
                "path": meta["path"],
                "section_id": meta["section_id"],
                "section_name": meta["section_name"],
                "chunk_index": 0,
                "is_12plus1_outlier": False,
                "score": 1.0,
                "excerpt": excerpt,
            }],
        }

    # Build per-book chunk lists so every matched hit expands with neighbor chunks (full surrounding context!)
    per_book_chunks: dict[str, list[str]] = {}
    all_chunks: list[tuple[dict[str, Any], int, str]] = []
    for meta, text in loaded_books:
        c_list = _split_book_chunks(text, chunk_chars=1600)
        per_book_chunks[meta["id"]] = c_list
        for ci, chunk in enumerate(c_list):
            all_chunks.append((meta, ci, chunk))

    ranked = _rank_chunks_12plus1(all_chunks, _tokenize_for_recall(q_text), max_hits=hit_limit * 2)
    bounded_hits: list[dict[str, Any]] = []
    used_chars = 0
    seen_spans: set[tuple[str, int]] = set()
    for item in ranked:
        if len(bounded_hits) >= hit_limit:
            break
        remaining = char_budget - used_chars
        if remaining < 200:
            break
        bid = item["book_id"]
        ci = int(item["chunk_index"])
        if (bid, ci) in seen_spans:
            continue
        c_list = per_book_chunks.get(bid) or [item["excerpt"]]
        lo = max(0, ci - 1)
        hi = min(len(c_list), ci + 2)
        for s_idx in range(lo, hi):
            seen_spans.add((bid, s_idx))
        exc = "\n\n".join(c_list[lo:hi])
        if len(exc) > remaining:
            exc = exc[: max(160, remaining - 3)] + "..."
        item_copy = dict(item, excerpt=exc, context_chunks=f"{lo}-{hi - 1}/{len(c_list)}")
        bounded_hits.append(item_copy)
        used_chars += len(exc)

    return {
        "ok": True,
        "library_enabled": True,
        "active_selection": active_sel,
        "query": q_text,
        "matched_books": len(loaded_books),
        "books": book_catalog,
        "returned_hits": len(bounded_hits),
        "hits": bounded_hits,
    }
