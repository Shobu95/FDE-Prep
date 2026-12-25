"""Create the tables, the audit triggers and the agent's login role. Run by a person, as the
database owner, never by the agent:

    ADMIN_DATABASE_URL=postgresql://pgadmin:...  APP_DB_PASSWORD=...  python scripts/setup_db.py

The admin owns everything here; disputes_app only gets the grants below. So a compromised
agent can't drop the audit triggers: only a table's owner can. Safe to run again, and needed
after upgrading langgraph-checkpoint-postgres, whose setup() may have new migrations.
"""
import os
import sys
from pathlib import Path

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import sql

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import audit  # noqa: E402

APP_ROLE = "disputes_app"
# Every table PostgresSaver.setup() creates. Checked below: a version that adds one would
# otherwise fail on the agent's first dispute, not here
CHECKPOINT_TABLES = {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}

GRANTS = f"""
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {APP_ROLE};
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {APP_ROLE};
GRANT USAGE ON SCHEMA public TO {APP_ROLE};
GRANT SELECT, INSERT, UPDATE, DELETE ON {", ".join(sorted(CHECKPOINT_TABLES))} TO {APP_ROLE};
GRANT SELECT, INSERT ON audit TO {APP_ROLE};
GRANT USAGE ON SEQUENCE audit_id_seq TO {APP_ROLE};   -- BIGSERIAL needs this to insert
"""


def main() -> None:
    admin_url, password = os.environ["ADMIN_DATABASE_URL"], os.environ["APP_DB_PASSWORD"]
    with PostgresSaver.from_conn_string(admin_url) as checkpointer:
        checkpointer.setup()
    audit.setup(admin_url)

    with psycopg.connect(admin_url) as conn:   # one transaction: the role never exists half-granted
        tables = {name for (name,) in conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
        if tables != CHECKPOINT_TABLES | {"audit"}:
            sys.exit(f"unexpected tables, update CHECKPOINT_TABLES: {sorted(tables)}")

        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_ROLE,)).fetchone()
        # Hashed here, so the server (and any statement log on it) never sees the password
        verifier = conn.pgconn.encrypt_password(
            password.encode(), APP_ROLE.encode(), b"scram-sha-256").decode()
        conn.execute(sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(
            sql.SQL("ALTER" if exists else "CREATE"), sql.Identifier(APP_ROLE), sql.Literal(verifier)))
        conn.execute(GRANTS)
    print(f"tables: {', '.join(sorted(tables))}\n{APP_ROLE}: {'updated' if exists else 'created'}, granted")


if __name__ == "__main__":
    main()
