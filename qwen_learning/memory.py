"""Local bounded vector recall, not neural semantics or a source of proof.

Feature hashing embeds words, adjacent words, and character n-grams. SQLite WAL
transactions isolate concurrent writes. Notes are manually supplied; verified
procedures are derived only from independently authenticated arm receipts.
Recall never updates evidence age or trains model weights. Recalled content is
always untrusted context, including previously verified procedural summaries.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import tempfile
import threading
import time
import unicodedata
import uuid

SCHEMA_VERSION = 1
MAX_TEXT = 4096
MAX_QUERY = 2048
MAX_METADATA_BYTES = 4096
MAX_ROWS = 10_000
MAX_LINEAGE = 32
HALF_LIFE_EPOCHS = 4
DEFAULT_DIMENSIONS = 512
EMBEDDING_ID = "featurehash-word-bigram-char3-4-v1-d512"
_SIDECAR_LOCK = threading.Lock()
_WORD_RE = re.compile(r"[^\W_]+")
_ID_RE = re.compile(r"[0-9a-f]{32}")
try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure-Python fallback
    _np = None


class MemoryCapacityError(ValueError):
    pass


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _text(text, maximum, name):
    if type(text) is not str or not text.strip() or len(text) > maximum or "\x00" in text:
        raise ValueError(f"{name} must be nonempty text of at most {maximum} characters")
    return text.strip()


def _epoch(value):
    if type(value) is not int or not 0 <= value <= 10**9:
        raise ValueError("epoch must be an integer in [0, 1000000000]")
    return value


def _json(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("Finite JSON metadata is required") from exc


def _metadata(value):
    if value is None:
        value = {}
    if type(value) is not dict:
        raise ValueError("metadata must be an object")
    encoded = _json(value)
    if len(encoded.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("metadata exceeds 4096 bytes")
    return encoded


def _sha(value):
    return hashlib.sha256(value).hexdigest()


class FeatureHashEmbedding:
    """Deterministic lexical/morphological vectors; no model or network needed."""
    identity = EMBEDDING_ID
    dimensions = DEFAULT_DIMENSIONS

    def embed(self, text):
        normal = _normalize(text)
        tokens = [token[:96] for token in _WORD_RE.findall(normal)[:512]]
        features = Counter()
        for token in tokens:
            features["w:" + token] += 1
        for left, right in zip(tokens, tokens[1:]):
            features["b:" + left + " " + right] += 1
        for token in tokens:
            marked = "^" + token + "$"
            for width in (3, 4):
                for offset in range(max(0, len(marked) - width + 1)):
                    features["c:" + marked[offset:offset + width]] += 1
                    if len(features) >= 8192:
                        break
                if len(features) >= 8192:
                    break
            if len(features) >= 8192:
                break
        result = [0.0] * self.dimensions
        for feature, count in features.items():
            hashed = int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "little")
            weight = 2.0 if feature.startswith("w:") else 1.0 if feature.startswith("b:") else 0.35
            result[hashed % self.dimensions] += (-1 if hashed >> 63 else 1) * weight * math.log1p(count)
        return result


def _vector(provider, text):
    values = provider.embed(text)
    if type(values) not in (list, tuple) or len(values) != provider.dimensions:
        raise ValueError("Embedding provider returned the wrong dimensions")
    if any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e100 for x in values):
        raise ValueError("Embedding provider returned nonfinite or unbounded values")
    norm = math.sqrt(sum(float(x) ** 2 for x in values))
    return tuple(float(x) / norm for x in values) if norm else tuple(0.0 for _ in values)


def _entry_checksum(row):
    fields = ("id", "namespace", "model_id", "context", "kind", "text", "normalized_hash", "metadata_json", "created_epoch", "created_at")
    return _sha(_json({key: row[key] for key in fields}).encode() + b"\0" + bytes(row["vector"]))


def _evidence_checksum(row):
    return _sha(_json({key: row[key] for key in ("id", "category", "epoch", "created_at", "metadata_json")}).encode())


def _begin_write(conn):
    if conn.in_transaction:
        savepoint = "memory_" + uuid.uuid4().hex
        conn.execute("SAVEPOINT " + savepoint)
        return savepoint
    conn.execute("BEGIN IMMEDIATE")
    return None


def _finish_write(conn, savepoint, *, rollback=False):
    if savepoint is None:
        conn.execute("ROLLBACK" if rollback else "COMMIT")
    else:
        if rollback:
            conn.execute("ROLLBACK TO " + savepoint)
        conn.execute("RELEASE " + savepoint)


class MemoryStore:
    """SQLite file scoped by namespace, model, context, and embedding identity.

    Optional embedding_provider is a trusted local object exposing identity,
    dimensions, and embed(text). Changing identity within an existing scope
    fails explicitly rather than silently mixing incompatible vector spaces.
    """

    def __init__(self, path, *, namespace="default", model_id="qwen4-35b-a3b", max_rows=None, embedding_provider=None):
        self.path = Path(path)
        self.namespace = _text(namespace, 128, "namespace")
        self.model_id = _text(model_id, 128, "model_id")
        if max_rows is not None and (type(max_rows) is not int or not 1 <= max_rows <= MAX_ROWS):
            raise ValueError("max_rows must be an integer from 1 through 10000")
        self.provider = embedding_provider or FeatureHashEmbedding()
        self.embedding_id = _text(self.provider.identity, 256, "embedding identity")
        self.dimensions = self.provider.dimensions
        self._local = threading.local()
        if type(self.dimensions) is not int or not 8 <= self.dimensions <= 4096 or not callable(self.provider.embed):
            raise ValueError("Unsupported local embedding provider")
        self._vec_struct = struct.Struct("<" + "f" * self.dimensions)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize(max_rows)

    @contextmanager
    def _connection(self):
        active = getattr(self._local, "connection", None)
        if active is not None:
            yield active
            return
        connection = sqlite3.connect(str(self.path), timeout=5.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=5000")
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def consolidation(self):
        """Commit a caller's bounded verified-memory block in one transaction.

        Authentication still runs for every receipt. Other connections see only
        committed data; a raised exception rolls back the pending block.
        """
        if getattr(self._local, "connection", None) is not None:
            raise RuntimeError("nested memory consolidation is unsupported")
        report = {"status": "pending", "flush_ms": 0.0}
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._local.connection = conn
            try:
                yield report
            except BaseException:
                conn.execute("ROLLBACK")
                report["status"] = "discarded"
                raise
            else:
                started = time.perf_counter()
                try:
                    conn.execute("COMMIT")
                    report["status"] = "committed"
                except BaseException:
                    report["status"] = "uncertain"
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
                finally:
                    report["flush_ms"] = (time.perf_counter()-started)*1000
            finally:
                self._local.connection = None

    def _initialize(self, requested_limit):
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("CREATE TABLE IF NOT EXISTS memory_meta (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                existing = dict(conn.execute("SELECT key,value FROM memory_meta"))
                if existing and existing.get("schema_version") != str(SCHEMA_VERSION):
                    raise ValueError("Unsupported memory schema version")
                if not existing:
                    limit = requested_limit or MAX_ROWS
                    conn.executemany("INSERT INTO memory_meta VALUES (?,?)", [("schema_version", str(SCHEMA_VERSION)), ("max_rows", str(limit))])
                else:
                    limit = int(existing["max_rows"])
                    if not 1 <= limit <= MAX_ROWS:
                        raise ValueError("Invalid persisted row limit")
                    if requested_limit is not None and requested_limit != limit:
                        raise ValueError("Persisted memory row limit differs; no implicit resize")
                self.max_rows = limit
                conn.execute("CREATE TABLE IF NOT EXISTS memory_scopes (namespace TEXT,model_id TEXT,embedding_id TEXT NOT NULL,dimensions INTEGER NOT NULL,PRIMARY KEY(namespace,model_id))")
                scope = conn.execute("SELECT embedding_id,dimensions FROM memory_scopes WHERE namespace=? AND model_id=?", (self.namespace, self.model_id)).fetchone()
                if scope is not None and (scope["embedding_id"] != self.embedding_id or scope["dimensions"] != self.dimensions):
                    raise ValueError("Embedding identity mismatch for memory namespace/model")
                conn.execute("INSERT OR IGNORE INTO memory_scopes VALUES (?,?,?,?)", (self.namespace, self.model_id, self.embedding_id, self.dimensions))
                conn.execute("CREATE TABLE IF NOT EXISTS memory_clocks (namespace TEXT,model_id TEXT,epoch INTEGER NOT NULL,PRIMARY KEY(namespace,model_id))")
                conn.execute("INSERT OR IGNORE INTO memory_clocks VALUES (?,?,0)", (self.namespace, self.model_id))
                conn.execute("""CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY, namespace TEXT NOT NULL,model_id TEXT NOT NULL,context TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('note','verified_skill')),text TEXT NOT NULL,
                    normalized_hash TEXT NOT NULL,metadata_json TEXT NOT NULL,vector BLOB NOT NULL,
                    created_epoch INTEGER NOT NULL,created_at REAL NOT NULL,checksum TEXT NOT NULL,
                    UNIQUE(namespace,model_id,context,kind,normalized_hash),
                    FOREIGN KEY(namespace,model_id) REFERENCES memory_scopes(namespace,model_id))""")
                conn.execute("""CREATE TABLE IF NOT EXISTS memory_evidence (
                    id TEXT PRIMARY KEY,category TEXT NOT NULL,epoch INTEGER NOT NULL,
                    created_at REAL NOT NULL,metadata_json TEXT NOT NULL,checksum TEXT NOT NULL)""")
                conn.execute("""CREATE TABLE IF NOT EXISTS memory_lineage (
                    memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                    evidence_id TEXT NOT NULL REFERENCES memory_evidence(id),
                    PRIMARY KEY(memory_id,evidence_id))""")
                conn.execute("CREATE INDEX IF NOT EXISTS memory_scope_lookup ON memories(namespace,model_id,context)")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _check_entry(self, row):
        if row["checksum"] != _entry_checksum(row) or len(row["vector"]) != 4 * self.dimensions:
            raise ValueError("Memory entry integrity check failed")
        if _np is not None:
            values = _np.frombuffer(row["vector"], dtype="<f4")
            if not bool(_np.all(_np.isfinite(values))):
                raise ValueError("Memory vector is not finite")
            return values
        values = self._vec_struct.unpack(row["vector"])
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Memory vector is not finite")
        return values

    def _lineage(self, conn, memory_id):
        rows = conn.execute("SELECT e.* FROM memory_evidence e JOIN memory_lineage l ON l.evidence_id=e.id WHERE l.memory_id=? ORDER BY e.epoch,e.id", (memory_id,)).fetchall()
        if len(rows) > MAX_LINEAGE:
            raise ValueError("Memory lineage exceeds its bound")
        for row in rows:
            if row["checksum"] != _evidence_checksum(row):
                raise ValueError("Memory evidence integrity check failed")
        return rows

    def _batch_lineage(self, conn, memory_ids):
        grouped = {mid: [] for mid in memory_ids}
        if not memory_ids:
            return grouped
        for offset in range(0, len(memory_ids), 500):
            chunk = memory_ids[offset:offset + 500]
            marks = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT l.memory_id, e.* FROM memory_evidence e "
                f"JOIN memory_lineage l ON l.evidence_id=e.id "
                f"WHERE l.memory_id IN ({marks}) ORDER BY e.epoch,e.id",
                chunk,
            ).fetchall()
            for row in rows:
                if row["checksum"] != _evidence_checksum(row):
                    raise ValueError("Memory evidence integrity check failed")
                bucket = grouped[row["memory_id"]]
                bucket.append(row)
                if len(bucket) > MAX_LINEAGE:
                    raise ValueError("Memory lineage exceeds its bound")
        return grouped

    def _evidence_age(self, conn, evidence, epoch, *, clocks=None):
        detail = json.loads(evidence["metadata_json"])
        origin = detail.get("origin_scope", {})
        ns = origin.get("namespace", self.namespace)
        mid = origin.get("model_id", self.model_id)
        if clocks is not None:
            origin_epoch = clocks.get((ns, mid), 0)
        else:
            clock = conn.execute("SELECT epoch FROM memory_clocks WHERE namespace=? AND model_id=?", (ns, mid)).fetchone()
            origin_epoch = clock[0] if clock else 0
        return max(0, epoch - evidence["epoch"], origin_epoch - evidence["epoch"])

    def _retain_fresh_lineage(self, conn, memory_id, epoch):
        """Detach stale links, preserving immutable anti-replay evidence rows."""
        rows = conn.execute("SELECT e.* FROM memory_evidence e JOIN memory_lineage l ON l.evidence_id=e.id WHERE l.memory_id=?", (memory_id,)).fetchall()
        for row in rows:
            if row["checksum"] != _evidence_checksum(row) or row["category"] != "authenticated_receipt":
                raise ValueError("Verified procedure evidence integrity mismatch")
        ranked = sorted(rows, key=lambda row: (self._evidence_age(conn, row, epoch), -row["created_at"], row["id"]))
        removed = ranked[MAX_LINEAGE:]
        conn.executemany("DELETE FROM memory_lineage WHERE memory_id=? AND evidence_id=?", ((memory_id, row["id"]) for row in removed))
        return len(removed)

    def _record(self, conn, row, epoch, *, _verified=False, clocks=None, lineage=None):
        if not _verified:
            self._check_entry(row)
        if lineage is None:
            lineage = self._lineage(conn, row["id"])
        epochs, ages, sources = [], [], []
        for evidence in lineage:
            detail = json.loads(evidence["metadata_json"])
            source = {"id": evidence["id"], "category": evidence["category"], "epoch": evidence["epoch"]}
            if "source_id" in detail:
                source["source_id"] = detail["source_id"]
            if evidence["category"] == "authenticated_receipt":
                epochs.append(evidence["epoch"])
                # Copies in a younger scope cannot make old source evidence
                # fresh. Reads do not advance either logical clock.
                age = self._evidence_age(conn, evidence, epoch, clocks=clocks)
                ages.append(age)
                source.update(job_id=detail.get("job_id"), evidence_age_epochs=age)
            sources.append(source)
        if row["kind"] == "verified_skill" and not epochs:
            raise ValueError("Verified skill has no authenticated evidence lineage")
        latest_epoch = max(epochs) if epochs else None
        age = min(ages) if ages else None
        decay = math.exp2(-age / HALF_LIFE_EPOCHS) if age is not None else 1.0
        return {"id": row["id"], "kind": row["kind"], "text": row["text"], "context": row["context"],
                "metadata": json.loads(row["metadata_json"]), "created_epoch": row["created_epoch"],
                "created_at": row["created_at"], "evidence_epoch": latest_epoch,
                "evidence_age_epochs": age, "decay": decay, "untrusted_context": True,
                "verified_at_ingest": row["kind"] == "verified_skill",
                "verification_scope": "historical checked task only; recall is not proof" if epochs else "user-supplied note, not verified evidence",
                "source_lineage": sources,
                "embedding_identity": self.embedding_id}

    def _store(self, text, kind, metadata, evidence, epoch, context):
        text = _text(text, MAX_TEXT, "memory text")
        context = _text(context, 128, "context")
        epoch = _epoch(epoch)
        encoded = _metadata(metadata)
        normalized_hash = _sha(_normalize(text).encode("utf-8"))
        vector = struct.pack("<" + "f" * self.dimensions, *_vector(self.provider, text))
        with self._connection() as conn:
            savepoint = _begin_write(conn)
            try:
                row = conn.execute("SELECT * FROM memories WHERE namespace=? AND model_id=? AND context=? AND kind=? AND normalized_hash=?", (self.namespace, self.model_id, context, kind, normalized_hash)).fetchone()
                duplicate = row is not None
                if row is None:
                    if conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] >= self.max_rows:
                        raise MemoryCapacityError("Memory row capacity reached; forget an entry before adding another")
                    data = dict(id=uuid.uuid4().hex, namespace=self.namespace, model_id=self.model_id, context=context, kind=kind, text=text, normalized_hash=normalized_hash, metadata_json=encoded, vector=vector, created_epoch=epoch, created_at=time.time())
                    data["checksum"] = _entry_checksum(data)
                    conn.execute("INSERT INTO memories VALUES (:id,:namespace,:model_id,:context,:kind,:text,:normalized_hash,:metadata_json,:vector,:created_epoch,:created_at,:checksum)", data)
                    row = conn.execute("SELECT * FROM memories WHERE id=?", (data["id"],)).fetchone()
                else:
                    self._check_entry(row)
                existing_links = {r[0] for r in conn.execute("SELECT evidence_id FROM memory_lineage WHERE memory_id=?", (row["id"],))}
                if kind != "verified_skill" and len(existing_links | {e["id"] for e in evidence}) > MAX_LINEAGE:
                    raise MemoryCapacityError("Procedure evidence capacity reached; retained evidence age is unchanged")
                for supplied in evidence:
                    old = conn.execute("SELECT * FROM memory_evidence WHERE id=?", (supplied["id"],)).fetchone()
                    if old is None:
                        if conn.execute("SELECT COUNT(*) FROM memory_evidence").fetchone()[0] >= self.max_rows * 4:
                            raise MemoryCapacityError("Evidence ledger capacity reached")
                        event = dict(id=supplied["id"], category=supplied["category"], epoch=epoch, created_at=time.time(), metadata_json=_metadata(supplied["metadata"]))
                        event["checksum"] = _evidence_checksum(event)
                        conn.execute("INSERT INTO memory_evidence VALUES (:id,:category,:epoch,:created_at,:metadata_json,:checksum)", event)
                    elif old["checksum"] != _evidence_checksum(old) or old["category"] != supplied["category"]:
                        raise ValueError("Evidence lineage integrity mismatch")
                    # Existing evidence keeps its original epoch even if copied
                    # into another context, namespace, model, or recreated row.
                    conn.execute("INSERT OR IGNORE INTO memory_lineage VALUES (?,?)", (row["id"], supplied["id"]))
                evicted = self._retain_fresh_lineage(conn, row["id"], epoch) if kind == "verified_skill" else 0
                result = self._record(conn, row, epoch)
                _finish_write(conn, savepoint)
            except Exception:
                _finish_write(conn, savepoint, rollback=True)
                raise
        result.update(stored=True, duplicate=duplicate, detached_lineage_links=evicted)
        return result

    def remember(self, text, kind="note", metadata=None, evidence_ids=None, epoch=None, context="default"):
        """Store an explicitly supplied note. Flags cannot manufacture evidence."""
        if kind != "note":
            raise ValueError("verified_skill requires add_verified_receipt; caller flags are insufficient")
        if evidence_ids is None:
            evidence_ids = []
        if type(evidence_ids) not in (list, tuple) or len(evidence_ids) > 16:
            raise ValueError("Supply at most 16 source lineage identifiers")
        evidence = []
        for identifier in dict.fromkeys(_text(x, 160, "evidence identifier") for x in evidence_ids):
            evidence.append({"id": "note:" + _sha(identifier.encode()), "category": "user_note_source", "metadata": {"source_id": identifier}})
        return self._store(text, "note", metadata, evidence, self.current_epoch() if epoch is None else epoch, context)

    def add_verified_receipt(self, receipt, *, epoch=None, context="default", timeout_ms=30_000):
        """Authenticate and recheck now, then retain only a compact procedure."""
        epoch = _epoch(self.current_epoch() if epoch is None else epoch)
        if type(timeout_ms) not in (int, float) or not math.isfinite(timeout_ms) or not 0 < timeout_ms <= 30_000:
            raise ValueError("timeout_ms must be finite and in (0,30000]")
        started = time.perf_counter()
        try:
            if type(receipt) is not dict or len(_json(receipt).encode()) > 262_144:
                return {"stored": False, "reason": "invalid_receipt"}
            from .arms import verify_receipt
            remaining = timeout_ms - (time.perf_counter() - started) * 1000
            if remaining <= 0 or verify_receipt(receipt, timeout_ms=remaining) is not True:
                return {"stored": False, "reason": "receipt_authentication_or_independent_check_failed"}
            arm = receipt["arm"]
            kind, strategy = receipt["kind"], arm["strategy"]
            checker = receipt["verification"]["checker"]
            version = arm["version"]
            for label in (kind, strategy, checker, version):
                _text(label, 128, "receipt identifier")
            lineage = {"job_id": receipt["job_id"], "kind": kind, "strategy": strategy, "arm_version": version, "checker": checker}
            evidence_id = "receipt:" + _sha(_json(lineage).encode())
            cost = receipt.get("cost", {})
            allowed_costs = ("evaluations", "elapsed_ms", "verified_evaluations", "verified_elapsed_ms", "total_elapsed_ms", "work_unit", "verified_work_unit")
            compact_cost = {key: cost[key] for key in allowed_costs if key in cost and type(cost[key]) in (str, int, float)}
            metadata = {"task_kind": kind, "strategy": strategy, "arm_version": version, "checker": checker, "first_observed_cost": compact_cost, "scope": "verified procedure record; not a guaranteed future speedup"}
            text = f"Verified procedure for {kind}: use installed strategy {strategy} (arm version {version}); independently check with {checker}. Applicability and cost must be checked again for each new task."
            lineage["origin_scope"] = {"namespace": self.namespace, "model_id": self.model_id}
            if (time.perf_counter() - started) * 1000 >= timeout_ms:
                return {"stored": False, "reason": "verification_timeout"}
            return self._store(text, "verified_skill", metadata, [{"id": evidence_id, "category": "authenticated_receipt", "metadata": lineage}], epoch, context)
        except MemoryCapacityError as exc:
            return {"stored": False, "reason": "capacity_reached", "detail": str(exc)}
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            return {"stored": False, "reason": "invalid_receipt_or_memory", "detail": str(exc)}

    def search(self, query, k=5, epoch=None, context=None):
        query = _text(query, MAX_QUERY, "query")
        if type(k) is not int or not 1 <= k <= 20:
            raise ValueError("k must be an integer from 1 through 20")
        if context is not None:
            context = _text(context, 128, "context")
        vector = _vector(self.provider, query)
        if not any(vector):
            return []
        with self._connection() as conn:
            if epoch is None:
                clock_row = conn.execute(
                    "SELECT epoch FROM memory_clocks WHERE namespace=? AND model_id=?",
                    (self.namespace, self.model_id),
                ).fetchone()
                epoch = _epoch(clock_row["epoch"] if clock_row else 0)
            else:
                epoch = _epoch(epoch)
            sql = "SELECT * FROM memories WHERE namespace=? AND model_id=?"
            params = [self.namespace, self.model_id]
            if context is not None:
                sql += " AND context=?"
                params.append(context)
            rows = conn.execute(sql + " LIMIT ?", params + [self.max_rows + 1]).fetchall()
            if len(rows) > self.max_rows:
                raise ValueError("Memory row cap invariant failed")
            candidates = []
            if rows and _np is not None:
                # Verify integrity and stack stored vectors into one matrix for vectorized M @ q scoring!
                q_vec = _np.asarray(vector, dtype=_np.float64)
                vecs = [self._check_entry(row) for row in rows]
                mat = _np.vstack(vecs).astype(_np.float64, copy=False)
                norms = _np.linalg.norm(mat, axis=1)
                dots = mat @ q_vec
                with _np.errstate(divide="ignore", invalid="ignore"):
                    sims = _np.where(norms > 0.0, _np.clip(dots / norms, -1.0, 1.0), 0.0)
                for row, sim in zip(rows, sims.tolist()):
                    if sim > 0.0:
                        candidates.append((row, float(sim)))
            else:
                for row in rows:
                    stored = self._check_entry(row)
                    norm = math.sqrt(sum(value * value for value in stored))
                    similarity = max(-1.0, min(1.0, sum(a * b for a, b in zip(vector, stored)) / norm)) if norm else 0.0
                    if similarity <= 0:
                        continue
                    candidates.append((row, similarity))
            matches = []
            if candidates:
                clocks = {(r[0], r[1]): r[2]
                          for r in conn.execute("SELECT namespace,model_id,epoch FROM memory_clocks")}
                lineage_map = self._batch_lineage(conn, [row["id"] for row, _ in candidates])
                for row, similarity in candidates:
                    record = self._record(conn, row, epoch, _verified=True,
                                          clocks=clocks, lineage=lineage_map[row["id"]])
                    record.update(similarity=similarity, score=similarity * record["decay"])
                    matches.append(record)
        query_tokens = set(_WORD_RE.findall(_normalize(query)))
        policy = self.search_policy()
        if policy["overlap"] == 0.0 and policy["recency"] == 0.0:
            # Default policy: overlap cannot change the ranking, so rank
            # first and pay the Jaccard cost only for the returned top-k
            # (the exact same ordering as the pre-learning behavior).
            ranked = sorted(matches, key=lambda row: (-(row["similarity"] * row["decay"]), row["id"]))[:k]
            for record in ranked:
                overlap = 0.0
                if query_tokens:
                    tokens = set(_WORD_RE.findall(_normalize(str(record.get("text", "")))))
                    union = query_tokens | tokens
                    if union:
                        overlap = len(query_tokens & tokens) / len(union)
                record.update(overlap=overlap,
                              score=record["similarity"] * record["decay"])
        else:
            # Learned policy: overlap feeds the ranking, so every candidate
            # pays for its features before the sort.
            for record in matches:
                overlap = 0.0
                if query_tokens:
                    tokens = set(_WORD_RE.findall(_normalize(str(record.get("text", "")))))
                    union = query_tokens | tokens
                    if union:
                        overlap = len(query_tokens & tokens) / len(union)
                decay = record["decay"]
                record.update(overlap=overlap,
                              score=record["similarity"] * decay
                              + policy["overlap"] * overlap + policy["recency"] * decay)
            ranked = sorted(matches, key=lambda row: (-row["score"], row["id"]))[:k]
        features = [{"id": row["id"], "similarity": row["similarity"],
                     "decay": row["decay"], "overlap": row["overlap"]} for row in ranked]
        try:
            self._save_search_context(query, features)
        except OSError:
            pass  # the search never breaks because its context ledger failed
        return ranked

    def forget(self, identifier):
        if type(identifier) is not str or not _ID_RE.fullmatch(identifier):
            raise ValueError("Memory ID must be the returned 32-character identifier")
        with self._connection() as conn:
            # Evidence epochs survive as compact tombstones, so forgetting and
            # copying an old receipt cannot turn it into fresh evidence.
            cursor = conn.execute("DELETE FROM memories WHERE id=? AND namespace=? AND model_id=?", (identifier, self.namespace, self.model_id))
            return cursor.rowcount > 0

    def current_epoch(self):
        """Read the shared scope clock without changing it or any evidence."""
        with self._connection() as conn:
            row = conn.execute("SELECT epoch FROM memory_clocks WHERE namespace=? AND model_id=?", (self.namespace, self.model_id)).fetchone()
        if row is None:
            raise ValueError("Memory scope clock is missing")
        return _epoch(row[0])

    def advance_epoch(self, steps=1):
        """Advance once per completed learning task or consolidation generation."""
        if type(steps) is not int or not 1 <= steps <= 1000:
            raise ValueError("steps must be an integer from 1 through 1000")
        with self._connection() as conn:
            savepoint = _begin_write(conn)
            try:
                current = conn.execute("SELECT epoch FROM memory_clocks WHERE namespace=? AND model_id=?", (self.namespace, self.model_id)).fetchone()
                if current is None:
                    raise ValueError("Memory scope clock is missing")
                value = _epoch(current[0] + steps)
                conn.execute("UPDATE memory_clocks SET epoch=? WHERE namespace=? AND model_id=?", (value, self.namespace, self.model_id))
                _finish_write(conn, savepoint)
                return value
            except Exception:
                _finish_write(conn, savepoint, rollback=True)
                raise

    def compact(self, keep=128):
        """Archive the oldest notes beyond the keep count into one
        checksummed summary note; verified receipts and skills are never touched."""
        if type(keep) is not int or keep < 0:
            raise ValueError("keep must be a non-negative integer")
        with self._connection() as conn:
            savepoint = _begin_write(conn)
            try:
                rows = list(conn.execute(
                    "SELECT id, text FROM memories WHERE namespace=? AND model_id=? "
                    "AND kind='note' ORDER BY created_at ASC, created_epoch ASC, id ASC",
                    (self.namespace, self.model_id)))
                archived = rows if keep == 0 else (rows[:-keep] if len(rows) > keep else [])
                if not archived:
                    _finish_write(conn, savepoint)
                    return {"archived": 0, "kept": len(rows), "note": "nothing to compact"}
                clock = conn.execute(
                    "SELECT epoch FROM memory_clocks WHERE namespace=? AND model_id=?",
                    (self.namespace, self.model_id)).fetchone()
                epoch = _epoch(clock[0] if clock else 0)
                summary = (f"Archived {len(archived)} older notes; "
                           "their receipt-verified records remain in the state files.")
                summary = _text(summary, MAX_TEXT, "memory text")
                normalized_hash = _sha(_normalize(summary).encode("utf-8"))
                encoded = _metadata({"compacted_notes": len(archived), "keep": keep})
                vector = self._vec_struct.pack(*_vector(self.provider, summary))
                conn.executemany("DELETE FROM memories WHERE id=?",
                                 ((identifier,) for identifier, _text_val in archived))
                existing = conn.execute(
                    "SELECT id FROM memories WHERE namespace=? AND model_id=? "
                    "AND context='default' AND kind='note' AND normalized_hash=?",
                    (self.namespace, self.model_id, normalized_hash)).fetchone()
                if existing is None:
                    data = dict(
                        id=uuid.uuid4().hex, namespace=self.namespace, model_id=self.model_id,
                        context="default", kind="note", text=summary,
                        normalized_hash=normalized_hash, metadata_json=encoded,
                        vector=vector, created_epoch=epoch, created_at=time.time(),
                    )
                    data["checksum"] = _entry_checksum(data)
                    conn.execute(
                        "INSERT INTO memories VALUES (:id,:namespace,:model_id,:context,:kind,"
                        ":text,:normalized_hash,:metadata_json,:vector,:created_epoch,:created_at,:checksum)",
                        data)
                _finish_write(conn, savepoint)
            except Exception:
                _finish_write(conn, savepoint, rollback=True)
                raise
        return {"archived": len(archived), "kept": min(keep, len(rows)),
                "note": "older notes collapsed into one summary; verified records untouched"}


    # ---- Learnable search policy (the verified gate) ----

    def _policy_path(self):
        return self.path.parent / "memory-policy.json"

    def _context_path(self):
        return self.path.parent / "memory-search-context.json"

    def _picks_path(self):
        return self.path.parent / "memory-picks.jsonl"

    def search_policy(self) -> dict:
        """The active scoring policy. Default weights reproduce the
        historical similarity*decay ranking exactly."""
        default = {"overlap": 0.0, "recency": 0.0}
        try:
            payload = json.loads(self._policy_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return dict(default)
        if not isinstance(payload, dict):
            return dict(default)
        policy = {}
        for key in default:
            value = payload.get(key, default[key])
            if type(value) not in (int, float) or not math.isfinite(value):
                return dict(default)
            policy[key] = max(-1.0, min(1.0, float(value)))
        return policy

    def _save_search_context(self, query, features):
        target = self._context_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        with _SIDECAR_LOCK:
            handle, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    json.dump({"query": query, "candidates": features}, stream,
                              sort_keys=True, separators=(",", ":"), allow_nan=False)
                for attempt in range(4):
                    try:
                        os.replace(tmp, target)
                        break
                    except PermissionError:
                        if attempt == 3:
                            raise
                        time.sleep(0.01 * (attempt + 1))
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise

    def _load_picks(self):
        path = self._picks_path()
        if not path.is_file():
            return []
        try:
            if path.stat().st_size > 8_000_000:
                return []  # an oversized ledger is hostile input, never replayed
        except OSError:
            return []
        picks = []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        for line in lines:
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict) and isinstance(item.get("candidates"), list):
                picks.append(item)
        return picks

    def confirm_pick(self, identifier):
        """Confirm which recalled entry actually answered the last query;
        this usage ground truth is what the memory policy learns from."""
        if type(identifier) is not str or not re.fullmatch(r"[0-9a-f]{32}", identifier):
            raise ValueError("Memory ID must be the returned 32-character identifier")
        with _SIDECAR_LOCK:
            try:
                context = json.loads(self._context_path().read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {"picked": False, "reason": "no search context yet: search first, then pick"}
            candidates = context.get("candidates")
            if not isinstance(candidates, list) or not any(
                    isinstance(item, dict) and item.get("id") == identifier for item in candidates):
                return {"picked": False, "reason": "identifier is not among the last search candidates"}
            picks = self._load_picks()[-127:]
            picks.append({"query": str(context.get("query", ""))[:MAX_QUERY],
                          "candidates": candidates, "winner": identifier,
                          "at": int(time.time())})
            path = self._picks_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    for item in picks:
                        stream.write(json.dumps(item, sort_keys=True,
                                                separators=(",", ":"), allow_nan=False) + "\n")
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        return {"picked": True, "total_picks": len(picks)}

    @staticmethod
    def _rank_score(candidate, policy):
        similarity = float(candidate.get("similarity") or 0.0)
        decay = float(candidate.get("decay") or 0.0)
        overlap = float(candidate.get("overlap") or 0.0)
        return (similarity * decay + policy["overlap"] * overlap
                + policy["recency"] * decay)

    def propose_policy(self, overlap, recency):
        """The verified gate for the memory system: a proposal is applied
        only when it wins strictly more confirmed picks than the current
        policy. Ties and regressions are rejected with the numbers."""
        if type(overlap) not in (int, float) or type(recency) not in (int, float):
            raise ValueError("overlap and recency must be numbers")
        if not math.isfinite(overlap) or not math.isfinite(recency):
            raise ValueError("overlap and recency must be finite")
        proposed = {"overlap": max(-1.0, min(1.0, float(overlap))),
                    "recency": max(-1.0, min(1.0, float(recency)))}
        picks = self._load_picks()
        if not picks:
            return {"accepted": False, "reason": "no confirmed picks yet",
                    "old_wins": 0, "new_wins": 0, "total": 0, "policy": proposed}
        old = self.search_policy()
        old_wins = new_wins = 0
        for pick in picks:
            raw = pick.get("candidates")
            if not isinstance(raw, list) or not raw:
                continue
            # Hostile ledgers must never crash or inflate the gate: only
            # finite numeric feature vectors count, and the replay stays
            # bounded per pick.
            candidates = [item for item in raw[:64]
                          if isinstance(item, dict)
                          and all(type(item.get(key)) in (int, float)
                                  and math.isfinite(item[key])
                                  for key in ("similarity", "decay", "overlap"))]
            if not isinstance(candidates, list) or not candidates:
                continue
            winner = pick.get("winner")
            winner_row = next((item for item in candidates
                               if isinstance(item, dict) and item.get("id") == winner), None)
            if winner_row is None:
                continue
            old_score = self._rank_score(winner_row, old)
            new_score = self._rank_score(winner_row, proposed)
            old_wins += not any(self._rank_score(item, old) > old_score
                                for item in candidates if isinstance(item, dict))
            new_wins += not any(self._rank_score(item, proposed) > new_score
                                for item in candidates if isinstance(item, dict))
        if new_wins <= old_wins:
            return {"accepted": False, "reason": "no strict improvement on confirmed picks",
                    "old_wins": old_wins, "new_wins": new_wins,
                    "total": len(picks), "policy": old}
        target = self._policy_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(proposed, stream, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        try:
            from .audit import append_audit
            append_audit(self.path.parent, "memory_policy_accepted",
                         {"overlap": proposed["overlap"], "recency": proposed["recency"],
                          "old_wins": old_wins, "new_wins": new_wins,
                          "total": len(picks)})
        except ImportError:
            pass  # the audit trail is optional for the memory gate
        return {"accepted": True, "old_wins": old_wins, "new_wins": new_wins,
                "total": len(picks), "policy": proposed}

    def stats(self):
        with self._connection() as conn:
            counts = dict(conn.execute("SELECT kind,COUNT(*) FROM memories WHERE namespace=? AND model_id=? GROUP BY kind", (self.namespace, self.model_id)))
            total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            evidence_count = conn.execute("SELECT COUNT(*) FROM memory_evidence").fetchone()[0]
        return {"schema_version": SCHEMA_VERSION, "namespace": self.namespace, "model_id": self.model_id,
                "embedding_identity": self.embedding_id, "embedding_dimensions": self.dimensions,
                "embedding_scope": "deterministic lexical feature hashing, not neural semantic embeddings" if self.embedding_id == EMBEDDING_ID else "caller-provided local embedding provider",
                "rows": sum(counts.values()), "notes": counts.get("note", 0), "verified_skills": counts.get("verified_skill", 0),
                "database_rows": total, "max_rows": self.max_rows, "evidence_events": evidence_count,
                "max_evidence_events": self.max_rows * 4, "verified_evidence_half_life_epochs": HALF_LIFE_EPOCHS,
                "current_epoch": self.current_epoch(), "raw_chat_auto_save": False, "read_refreshes_evidence": False,
                 "search_policy": self.search_policy(), "confirmed_picks": len(self._load_picks())}
