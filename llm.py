"""The one place classify and assess get a structured answer from an LLM: Groq first,
OpenRouter's Nemotron when Groq is down or rate-limited."""
import logging
import os
import re

import groq
import openai
from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

load_dotenv()   # both clients below are built at import time and need their keys

log = logging.getLogger(__name__)

PRIMARY_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "nvidia/nemotron-3.5-super-vl:free"

# What the fallback's own eval score means. Decided 2026-12-22, BEFORE measuring it, so the
# bar can't drift to fit the number. Measured on the classification eval
# (FORCE_FALLBACK=1 evals/run_eval.py), against the CI gate in run_eval.py (accuracy 0.93,
# 10.4 precision 0.85):
#   passes the gate                  -> normal: fallback output is treated like the primary's
#   accuracy 0.80 up to the gate     -> usable, but flagged: a fallback-written dispute shows a
#      (or passes accuracy but          banner and needs two approvals (four-eyes), any amount
#      misses 10.4 precision)
#   accuracy below 0.80              -> don't use: no fallback; an outage fails the dispute
#                                       loudly instead of letting a weak model write it
FALLBACK_ACCURACY_FLOOR = 0.80
# Until the fallback is measured, it's treated as the middle band: flag + four-eyes
FALLBACK_NEEDS_FOUR_EYES = True

# Client-side throttle: a safety net, not the bottleneck. If the provider's limit ever drops
# again, this caps how fast we can hit it. It was 0.15/s (~9 a minute, sized for 8,000 tokens
# a minute), which made a 46-item eval take 5.5 minutes and every dispute wait ~7s between
# classify and assess. One limiter per process, shared by every primary call and thread
limiter = InMemoryRateLimiter(requests_per_second=2)
# max_retries=0 on both: call() below is the only retry layer. The SDKs' own default (2)
# would turn 3 attempts into 9 requests, and retry daily-quota 429s it can't tell apart
primary = ChatGroq(model=PRIMARY_MODEL, temperature=0, max_retries=0, rate_limiter=limiter)
fallback = ChatOpenAI(model=FALLBACK_MODEL, base_url="https://openrouter.ai/api/v1",
                      api_key=os.environ["OPENROUTER_API_KEY"], temperature=0, max_retries=0)

# Transient: worth retrying, then falling back. Not here, on purpose:
#   400 bad request, 413 too large: bugs in the request; they raise and fail loudly
#   401 authentication: a wrong key is a configuration bug; falling back would hide it
TRANSIENT = (groq.RateLimitError, groq.APITimeoutError,
             groq.APIConnectionError, groq.InternalServerError)
FALLBACK_TRANSIENT = (openai.RateLimitError, openai.APITimeoutError,
                      openai.APIConnectionError, openai.InternalServerError)

ATTEMPTS = 3
RETRY_WAIT = wait_exponential_jitter()   # module-level so tests can swap in wait_none()

# A 429 is either a per-minute limit (gone in seconds: retry) or a daily quota (gone in
# hours: retrying inside the run is guaranteed to fail). The status code and exception type
# are the same; only the message differs:
#   Groq:       "... on tokens per day (TPD): Limit 200000 ..."   (or requests per day, RPD)
#   OpenRouter: "Rate limit exceeded: free-models-per-day ..."
DAILY = re.compile(r"per[ -]day", re.IGNORECASE)


class DailyQuotaExceeded(Exception):
    """A provider's daily quota is used up. Not retried: nothing changes until it resets."""


def is_daily_quota(e: Exception) -> bool:
    return getattr(e, "status_code", None) == 429 and bool(DAILY.search(str(e)))


def call(client, transient: tuple, provider: str, schema, prompt):
    """One structured call with the only retry layer: transient errors are retried up to
    ATTEMPTS times; a daily-quota 429 raises DailyQuotaExceeded at once."""
    def retryable(e):
        return isinstance(e, transient) and not is_daily_quota(e)
    try:
        for attempt in Retrying(retry=retry_if_exception(retryable), stop=stop_after_attempt(ATTEMPTS),
                                wait=RETRY_WAIT, reraise=True):
            with attempt:
                return client.with_structured_output(schema).invoke(prompt)
    except transient as e:
        if is_daily_quota(e):
            raise DailyQuotaExceeded(f"{provider} daily quota used up: {e}") from e
        raise


def invoke_with_fallback(schema, prompt) -> tuple[object, str]:
    """(structured answer, model that wrote it).
    FORCE_FALLBACK=1: always the fallback (to evaluate it).
    NO_FALLBACK=1: never the fallback; a primary failure raises (the eval sets this, so every
    item measures the primary, and an outage shows up as an error, not a different model)."""
    if os.environ.get("FORCE_FALLBACK") and os.environ.get("NO_FALLBACK"):
        raise RuntimeError("FORCE_FALLBACK and NO_FALLBACK are both set")
    if os.environ.get("FORCE_FALLBACK"):
        return call(fallback, FALLBACK_TRANSIENT, "OpenRouter", schema, prompt), FALLBACK_MODEL
    try:
        return call(primary, TRANSIENT, "Groq", schema, prompt), PRIMARY_MODEL
    except (DailyQuotaExceeded, *TRANSIENT) as e:
        if os.environ.get("NO_FALLBACK"):
            raise
        why = "daily quota used up" if isinstance(e, DailyQuotaExceeded) else f"failed after {ATTEMPTS} attempts"
        log.warning("%s %s (%s: %s); falling back to %s",
                    PRIMARY_MODEL, why, type(e).__name__, e, FALLBACK_MODEL)
        return call(fallback, FALLBACK_TRANSIENT, "OpenRouter", schema, prompt), FALLBACK_MODEL
