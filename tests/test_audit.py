"""The audit log stays append-only through the credential-column migration."""
import sqlite3

import pytest

from audit import record

OLD_SCHEMA = """
CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, dispute_id TEXT NOT NULL,
    actor TEXT NOT NULL, action TEXT NOT NULL, at TEXT NOT NULL,
    payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL);
CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""


def test_old_table_gains_credential_and_keeps_its_rows(tmp_path):
    db = str(tmp_path / "audit.db")
    with sqlite3.connect(db) as conn:
        conn.executescript(OLD_SCHEMA)
        conn.execute("INSERT INTO audit (dispute_id, actor, action, at, payload_json, payload_sha256) "
                     "VALUES ('d1', 'ayesha', 'approve', 't', '{}', 'h')")
    record(db, "d2", "bilal", "approve", {}, credential="key:742397e1")
    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT dispute_id, actor, credential FROM audit ORDER BY id").fetchall()
        assert rows == [("d1", "ayesha", None), ("d2", "bilal", "key:742397e1")]
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE audit SET credential = 'forged' WHERE dispute_id = 'd1'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM audit")


def test_cli_reviews_record_no_credential(tmp_path):
    db = str(tmp_path / "audit.db")
    record(db, "d1", "ayesha", "approve", {})
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT credential FROM audit").fetchone() == (None,)
