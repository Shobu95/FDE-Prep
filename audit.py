"""Append-only record of every human decision on a dispute, and what the human was shown
when they made it. Kept apart from checkpoints.db: checkpoints get cleared during
development, and the audit log must outlive them."""
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

AUDIT_DB = "audit.db"

AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dispute_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    credential TEXT,                 -- fingerprint of the API key that acted, never the key;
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
    """Add columns that came after the table did. ALTER TABLE ADD COLUMN isn't an UPDATE or a
    DELETE, so the append-only triggers allow it; older rows read NULL."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(audit)")}
    if "credential" not in columns:
        conn.execute("ALTER TABLE audit ADD COLUMN credential TEXT")


def record(db_path: str, dispute_id: str, actor: str, action: str, payload: dict,
           credential: str | None = None) -> int:
    """Append one decision and return its row id. sort_keys makes the same payload always
    serialize, and so hash, the same way. Rows can't change, so a decision that didn't take
    effect is voided by a later row: action 'void', payload {"voids": <id>, "reason": ...}."""
    body = json.dumps(payload, sort_keys=True)
    digest = hashlib.sha256(body.encode()).hexdigest()
    at = datetime.now(timezone.utc).isoformat()
    # closing() because sqlite3's own context manager commits but never closes
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(AUDIT_SCHEMA)
        migrate(conn)
        with conn:   # one transaction: committed on success, rolled back on error
            cur = conn.execute(
                "INSERT INTO audit (dispute_id, actor, credential, action, at, payload_json, payload_sha256) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (dispute_id, actor, credential, action, at, body, digest))
        return cur.lastrowid
