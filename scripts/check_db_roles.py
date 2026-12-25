"""Prove what the agent's database role can't do, connected as that role:

    DATABASE_URL=postgresql://disputes_app:...  python scripts/check_db_roles.py

Every statement is rolled back, the audit INSERT included: a real one could never be removed.
Exits 1 if anything is allowed that shouldn't be, or refused that should work.
"""
import os
import sys
import uuid

import psycopg
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres import PostgresSaver

INSERT = ("INSERT INTO audit (dispute_id, actor, action, payload_json, payload_sha256) "
          "VALUES ('role-check', 'x', 'check', '{}', 'x')")
REFUSED = [
    "UPDATE audit SET actor = 'x'",
    "TRUNCATE audit",
    "DROP TRIGGER audit_no_change ON audit",
    # Other ways round the triggers, if the role could use them
    "DELETE FROM audit",
    "ALTER TABLE audit DISABLE TRIGGER ALL",
    "CREATE OR REPLACE FUNCTION audit_append_only() RETURNS trigger AS "
    "$$ BEGIN RETURN NEW; END $$ LANGUAGE plpgsql",
    "SET session_replication_role = replica",        # makes ordinary triggers stop firing
    "DROP TABLE audit",
    "CREATE TABLE mine (x int)",
]


def attempt(url: str, statement: str) -> psycopg.Error | None:
    with psycopg.connect(url) as conn:
        try:
            conn.execute(statement)
        except psycopg.Error as e:
            return e
        finally:
            conn.rollback()
    return None


def main() -> None:
    url, bad = os.environ["DATABASE_URL"], 0

    def show(ok, what, result):
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {' '.join(what.split())[:62]:<62}  {result}")

    with psycopg.connect(url) as conn:
        user, owner = conn.execute(
            "SELECT current_user, tableowner FROM pg_tables WHERE tablename = 'audit'").fetchone()
        member = conn.execute("SELECT pg_has_role(current_user, %s, 'MEMBER')", (owner,)).fetchone()[0]
        show(user != owner and not member, f"connected as {user}, audit owned by {owner}",
             "can act as the owner" if member else "separate roles")

    error = attempt(url, INSERT)
    show(error is None, INSERT, str(error).splitlines()[0] if error else "works (rolled back)")
    for statement in REFUSED:
        error = attempt(url, statement)
        # Specifically "insufficient privilege": an error from the trigger would mean the
        # role had been allowed to try
        show(isinstance(error, psycopg.errors.InsufficientPrivilege), statement,
             str(error).splitlines()[0] if error else "ALLOWED")

    # And the agent can still do its job: write, read and delete a checkpoint, without setup()
    thread = f"role-check-{uuid.uuid4()}"
    config = {"configurable": {"thread_id": thread, "checkpoint_ns": ""}}
    with PostgresSaver.from_conn_string(url) as saver:
        saver.put(config, empty_checkpoint(), {}, {})
        found = saver.get_tuple(config) is not None
        saver.delete_thread(thread)
        show(found and saver.get_tuple(config) is None, "checkpoint: write, read, delete", "works")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
