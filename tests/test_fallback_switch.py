"""Fallback and retry rules, with fake clients: no network, no retry waits.

- An outage is retried ATTEMPTS times, then falls back, unless NO_FALLBACK (the eval's
  integrity switch: a primary failure must raise, never quietly change the model measured)
- A daily-quota 429 is never retried: it raises DailyQuotaExceeded, or falls back at once"""
import groq
import httpx
import openai
import pytest
from tenacity import wait_none

from disputes import llm

REQUEST = httpx.Request("POST", "http://127.0.0.1:9")


def rate_limit(cls, message):
    return cls(message, response=httpx.Response(429, request=REQUEST), body=None)


OUTAGE = groq.APIConnectionError(request=REQUEST)
GROQ_PER_MINUTE = rate_limit(groq.RateLimitError, "Rate limit reached for model `openai/gpt-oss-120b` "
                             "on tokens per minute (TPM): Limit 8000, Used 7900. Please try again in 577ms.")
GROQ_PER_DAY = rate_limit(groq.RateLimitError, "Rate limit reached for model `openai/gpt-oss-120b` "
                          "on tokens per day (TPD): Limit 200000, Used 199500. Please try again in 14m24s.")
OPENROUTER_PER_DAY = rate_limit(openai.RateLimitError, "Rate limit exceeded: free-models-per-day. "
                                "Add 10 credits to unlock 1000 free model requests per day")


class Fake:
    """A client that raises `error` on every call (or answers, if error is None)."""
    def __init__(self, error=None, answer="answer"):
        self.error, self.answer, self.calls = error, answer, 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt):
        self.calls += 1
        if self.error:
            raise self.error
        return self.answer


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(llm, "RETRY_WAIT", wait_none())
    monkeypatch.delenv("FORCE_FALLBACK", raising=False)
    monkeypatch.delenv("NO_FALLBACK", raising=False)
    return monkeypatch


def clients(env, primary_error, fallback_error=None):
    primary, fallback = Fake(primary_error), Fake(fallback_error, answer="fallback answer")
    env.setattr(llm, "primary", primary)
    env.setattr(llm, "fallback", fallback)
    return primary, fallback


@pytest.mark.parametrize("error, daily", [
    (GROQ_PER_MINUTE, False),
    (GROQ_PER_DAY, True),
    (OPENROUTER_PER_DAY, True),
    (OUTAGE, False),
])
def test_is_daily_quota(error, daily):
    assert llm.is_daily_quota(error) is daily


def test_primary_answers(env):
    primary, fallback = clients(env, None)
    assert llm.invoke_with_fallback(object, "p") == ("answer", llm.PRIMARY_MODEL)
    assert (primary.calls, fallback.calls) == (1, 0)


@pytest.mark.parametrize("error", [OUTAGE, GROQ_PER_MINUTE])
def test_transient_retried_then_falls_back(env, error):
    primary, fallback = clients(env, error)
    assert llm.invoke_with_fallback(object, "p") == ("fallback answer", llm.FALLBACK_MODEL)
    assert (primary.calls, fallback.calls) == (llm.ATTEMPTS, 1)


def test_daily_quota_not_retried_falls_back_at_once(env):
    primary, fallback = clients(env, GROQ_PER_DAY)
    assert llm.invoke_with_fallback(object, "p") == ("fallback answer", llm.FALLBACK_MODEL)
    assert (primary.calls, fallback.calls) == (1, 1)


def test_no_fallback_raises_instead(env):
    primary, fallback = clients(env, OUTAGE)
    env.setenv("NO_FALLBACK", "1")
    with pytest.raises(groq.APIConnectionError):
        llm.invoke_with_fallback(object, "p")
    assert fallback.calls == 0


def test_no_fallback_daily_quota_raises_named_error(env):
    primary, fallback = clients(env, GROQ_PER_DAY)
    env.setenv("NO_FALLBACK", "1")
    with pytest.raises(llm.DailyQuotaExceeded, match="Groq daily quota used up"):
        llm.invoke_with_fallback(object, "p")
    assert (primary.calls, fallback.calls) == (1, 0)


def test_fallback_daily_cap_raises_named_error_without_retrying(env):
    primary, fallback = clients(env, None, fallback_error=OPENROUTER_PER_DAY)
    env.setenv("FORCE_FALLBACK", "1")
    with pytest.raises(llm.DailyQuotaExceeded, match="OpenRouter daily quota used up"):
        llm.invoke_with_fallback(object, "p")
    assert (primary.calls, fallback.calls) == (0, 1)


def test_bad_request_is_not_retried_or_hidden(env):
    bad = groq.BadRequestError("schema rejected", response=httpx.Response(400, request=REQUEST), body=None)
    primary, fallback = clients(env, bad)
    with pytest.raises(groq.BadRequestError):
        llm.invoke_with_fallback(object, "p")
    assert (primary.calls, fallback.calls) == (1, 0)


def test_force_and_no_fallback_together_is_an_error(env):
    clients(env, None)
    env.setenv("NO_FALLBACK", "1")
    env.setenv("FORCE_FALLBACK", "1")
    with pytest.raises(RuntimeError, match="both set"):
        llm.invoke_with_fallback(object, "p")
