"""Append-only record of every human decision on a dispute, and what the human was shown
when they made it. Kept apart from the checkpoints: checkpoints get cleared during
development, and the audit log must outlive them.

Two backends, chosen by DATABASE_URL: Postgres when it's set (the compose stack), SQLite
otherwise (the CLI and the tests, which need no database server). Same columns, same
append-only rule, same hash."""
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

# A postgresql:// URL, or a SQLite file path (the container's is on the /data volume)
AUDIT_DB = os.environ.get("DATABASE_URL") or os.environ.get("AUDIT_DB", "audit.db")


def is_postgres(target: str) -> bool:
    return target.startswith(("postgresql://", "postgres://"))


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dispute_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    key_id TEXT,                     -- fingerprint of the API key that acted, never the key;
                                     -- NULL for the CLI, which has no key
    action TEXT NOT NULL,            -- 'approve', 'reject', 'void', ...
    at TEXT NOT NULL,
    payload_json TEXT NOT NULL,      -- exactly what the actor was shown
    payload_sha256 TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""


def migrate(conn) -> None:
    """Bring an older SQLite table up to date. Neither ALTER is an UPDATE or a DELETE, so the
    append-only triggers allow both; rows from before key_id existed read NULL."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(audit)")}
    if "credential" in columns:          # 6a's name for it
        conn.execute("ALTER TABLE audit RENAME COLUMN credential TO key_id")
    elif "key_id" not in columns:
        conn.execute("ALTER TABLE audit ADD COLUMN key_id TEXT")


def _record_sqlite(path, dispute_id, actor, key_id, action, body, digest) -> int:
    at = datetime.now(timezone.utc).isoformat()
    # closing() because sqlite3's own context manager commits but never closes
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SQLITE_SCHEMA)
        migrate(conn)
        with conn:   # one transaction: committed on success, rolled back on error
            cur = conn.execute(
                "INSERT INTO audit (dispute_id, actor, key_id, action, at, payload_json, payload_sha256) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (dispute_id, actor, key_id, action, at, body, digest))
        return cur.lastrowid


# ---------------------------------------------------------------------------
# Postgres
# ---------------------------------------------------------------------------

POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id BIGSERIAL PRIMARY KEY,
    dispute_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    key_id TEXT,
    action TEXT NOT NULL,
    at TIMESTAMPTZ NOT NULL DEFAULT now(),
    payload_json JSONB NOT NULL,
    payload_sha256 TEXT NOT NULL
);

CREATE OR REPLACE FUNCTION audit_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit log is append-only';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS audit_no_change ON audit;
CREATE TRIGGER audit_no_change BEFORE UPDATE OR DELETE ON audit
    FOR EACH ROW EXECUTE FUNCTION audit_append_only();

-- Row triggers never fire on TRUNCATE, which empties the table without deleting rows one
-- by one. Without this, TRUNCATE audit would wipe the log past both triggers above
DROP TRIGGER IF EXISTS audit_no_truncate ON audit;
CREATE TRIGGER audit_no_truncate BEFORE TRUNCATE ON audit
    FOR EACH STATEMENT EXECUTE FUNCTION audit_append_only();
"""


def setup(target: str = None) -> None:
    """Create the Postgres table and triggers. Run as the owner, not per write: re-creating
    triggers on every insert would be slow and would race with concurrent writes. One
    transaction, so there is no moment with the table present and the triggers dropped.
    SQLite needs no call: its schema is IF NOT EXISTS and applied on each write."""
    target = target or AUDIT_DB
    if not is_postgres(target):
        return
    import psycopg   # only the Postgres path needs it

    with psycopg.connect(target) as conn:   # commits on a clean exit, rolls back on error
        conn.execute(POSTGRES_SCHEMA)


def _record_postgres(url, dispute_id, actor, key_id, action, body, digest) -> int:
    import psycopg

    with psycopg.connect(url) as conn:
        # %s, not ?: psycopg's parameter style. body goes in as the exact text that was
        # hashed; JSONB stores it reordered, so the hash is checked against json.dumps of
        # what comes back with sort_keys, never against the stored text
        row = conn.execute(
            "INSERT INTO audit (dispute_id, actor, key_id, action, payload_json, payload_sha256) "
            "VALUES (%s, %s, %s, %s, %s::jsonb, %s) RETURNING id",
            (dispute_id, actor, key_id, action, body, digest)).fetchone()
    return row[0]


# ---------------------------------------------------------------------------

def record(target: str, dispute_id: str, actor: str, action: str, payload: dict,
           key_id: str | None = None) -> int:
    """Append one decision and return its row id. sort_keys makes the same payload always
    serialize, and so hash, the same way: the hash is of these bytes, on either backend.
    Rows can't change, so a decision that didn't take effect is voided by a later row:
    action 'void', payload {"voids": <id>, "reason": ...}."""
    body = json.dumps(payload, sort_keys=True)
    digest = hashlib.sha256(body.encode()).hexdigest()
    write = _record_postgres if is_postgres(target) else _record_sqlite
    return write(target, dispute_id, actor, key_id, action, body, digest)
