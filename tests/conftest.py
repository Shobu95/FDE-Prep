"""Guardrail tests: deterministic code only, no LLM, no network, no quota.

Placeholder keys are set before anything imports main/llm (both build their clients at
import). They mean the test job needs no secrets, and that a test which accidentally
reached a model would fail on auth instead of spending quota. setdefault + load_dotenv's
no-override rule keep them in place even when a local .env has real keys."""
import json
import os
import sys
from pathlib import Path

for key in ("GROQ_API_KEY", "OPENROUTER_API_KEY"):
    os.environ.setdefault(key, "test-placeholder-never-valid")
os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")
# SQLite only: a DATABASE_URL in the shell would point the checkpointer and audit log at a
# real Postgres, and the tests would write to it
os.environ.pop("DATABASE_URL", None)
# bank/server.py reads these at import. Fixed test values: tests/test_bank_auth.py signs its
# tokens for exactly this tenant and audience, with a local key (no Entra ID, no network)
os.environ["AZURE_TENANT_ID"] = "00000000-0000-0000-0000-00000000test"
os.environ["BANK_CLIENT_ID"] = "11111111-1111-1111-1111-11111111bank"
os.environ["BANK_AUDIENCE"] = "api://dispute-bank-test"
# api.py reads this at import. Fixed test keys, not setdefault: the who-calls-what table
# in test_api.py is written against exactly these three callers
os.environ["API_KEYS"] = json.dumps({
    "key-sub-123": {"name": "dispute-portal", "role": "submitter"},
    "key-ay-456": {"name": "ayesha", "role": "supervisor"},
    "key-bi-789": {"name": "bilal", "role": "supervisor"},
})

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # import from the project root
