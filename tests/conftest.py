"""Guardrail tests: deterministic code only, no LLM, no network, no quota.

Placeholder keys are set before anything imports main/llm (both build their clients at
import). They mean the test job needs no secrets, and that a test which accidentally
reached a model would fail on auth instead of spending quota. setdefault + load_dotenv's
no-override rule keep them in place even when a local .env has real keys."""
import os
import sys
from pathlib import Path

for key in ("GROQ_API_KEY", "OPENROUTER_API_KEY"):
    os.environ.setdefault(key, "test-placeholder-never-valid")
os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # import from the project root
