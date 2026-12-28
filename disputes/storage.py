"""Where paused disputes are kept: Postgres or SQLite."""
import os
from contextlib import contextmanager

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()   # first: audit.py reads DATABASE_URL and AUDIT_DB when it's imported

from disputes import audit  # noqa: E402

# SQLite file for checkpoints when DATABASE_URL isn't set (see open_storage)
CHECKPOINT_DB = os.environ.get("CHECKPOINT_DB", "checkpoints.db")


@contextmanager
def open_storage():
    """The checkpointer, and the audit table ready beside it. Postgres when DATABASE_URL is
    set (the compose stack), SQLite otherwise (the CLI and the tests: no database server).
    The Postgres packages are imported only on that path, so CI doesn't need them.
    Creating tables is opt-in (DB_SETUP_ON_START, set only by the local compose stack): in
    Azure the agent connects as disputes_app, which owns nothing and so can't remove the audit
    triggers. There, scripts/setup_db.py creates everything, run by a person as the owner.
    CHECKPOINT_DB is read here, at call time, so tests can point it elsewhere."""
    url = os.environ.get("DATABASE_URL")
    if url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool   # PostgresSaver depends on it
        # A pool that tests each connection before handing it out, not from_conn_string's
        # single connection: once that drops (database restarted, idle too long), every
        # request fails until the agent restarts. The kwargs are the ones PostgresSaver needs
        with ConnectionPool(url, min_size=1, max_size=4, open=True,
                            check=ConnectionPool.check_connection,
                            kwargs={"autocommit": True, "prepare_threshold": 0,
                                    "row_factory": dict_row}) as pool:
            pool.wait(timeout=30)     # a bad URL or password stops startup, not the first request
            checkpointer = PostgresSaver(pool)
            if os.environ.get("DB_SETUP_ON_START"):
                checkpointer.setup()  # creates or migrates its tables; safe to run every start
                audit.setup(url)
            yield checkpointer
    else:
        with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
            yield checkpointer        # the SQLite audit table is created on its first write
