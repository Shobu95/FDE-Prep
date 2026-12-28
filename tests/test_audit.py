"""The SQLite audit log stays append-only through its migrations, and hashes the same bytes
whichever backend stores them."""
import hashlib
import json
import sqlite3

import pytest

from disputes import audit
from disputes.audit import record

# The table before key fingerprints, and 6a's version that called the column credential
BEFORE_KEYS = """
CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, dispute_id TEXT NOT NULL,
    actor TEXT NOT NULL, action TEXT NOT NULL, at TEXT NOT NULL,
    payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL);
CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""
WITH_CREDENTIAL = BEFORE_KEYS.replace("actor TEXT NOT NULL,", "actor TEXT NOT NULL, credential TEXT,")


def old_db(tmp_path, schema, *extra_cols):
    db = str(tmp_path / "audit.db")
    with sqlite3.connect(db) as conn:
        conn.executescript(schema)
        cols = ", ".join(("dispute_id", "actor", *extra_cols, "action", "at", "payload_json", "payload_sha256"))
        vals = ", ".join(["'d1'", "'ayesha'", *["'key:old'"] * len(extra_cols), "'approve'", "'t'", "'{}'", "'h'"])
        conn.execute(f"INSERT INTO audit ({cols}) VALUES ({vals})")
    return db


@pytest.mark.parametrize("schema, extra, old_key", [
    (BEFORE_KEYS, (), None),                         # column added, old row reads NULL
    (WITH_CREDENTIAL, ("credential",), "key:old"),   # column renamed, old value kept
])
def test_old_tables_migrate_to_key_id_and_stay_append_only(tmp_path, schema, extra, old_key):
    db = old_db(tmp_path, schema, *extra)
    record(db, "d2", "bilal", "approve", {}, key_id="key:742397e1")
    with sqlite3.connect(db) as conn:
        assert "credential" not in {r[1] for r in conn.execute("PRAGMA table_info(audit)")}
        rows = conn.execute("SELECT dispute_id, actor, key_id FROM audit ORDER BY id").fetchall()
        assert rows == [("d1", "ayesha", old_key), ("d2", "bilal", "key:742397e1")]
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE audit SET key_id = 'forged' WHERE dispute_id = 'd1'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM audit")


def test_cli_reviews_record_no_key_id(tmp_path):
    db = str(tmp_path / "audit.db")
    record(db, "d1", "ayesha", "approve", {})
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT key_id FROM audit").fetchone() == (None,)


def test_hash_is_of_the_sorted_json_bytes(tmp_path):
    """The bytes Postgres must hash too: its JSONB column reorders keys and drops spacing,
    so the hash is taken before the insert, from json.dumps(..., sort_keys=True)."""
    db = str(tmp_path / "audit.db")
    payload = {"z": 1, "a": {"y": [3, 2], "b": "x"}}
    record(db, "d1", "ayesha", "approve", payload)
    with sqlite3.connect(db) as conn:
        body, digest = conn.execute("SELECT payload_json, payload_sha256 FROM audit").fetchone()
    assert body == json.dumps(payload, sort_keys=True)
    assert digest == hashlib.sha256(body.encode()).hexdigest()


@pytest.mark.parametrize("target, postgres", [
    ("postgresql://u:p@db:5432/d", True), ("postgres://u:p@db/d", True),
    ("audit.db", False), ("/data/audit.db", False),
])
def test_backend_is_chosen_by_target(target, postgres):
    assert audit.is_postgres(target) is postgres


def test_setup_is_a_no_op_for_sqlite(tmp_path):
    audit.setup(str(tmp_path / "audit.db"))       # must not import psycopg or touch the file
    assert not (tmp_path / "audit.db").exists()
