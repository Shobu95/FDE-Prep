"""The eval's integrity switch: with NO_FALLBACK, a primary failure must raise, never
quietly hand the item to a different model. Fakes stand in for both clients, so no network
and no retry waits."""
import groq
import httpx
import pytest

import llm

OUTAGE = groq.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:9"))


class Failing:
    """A client whose every call fails like an outage; with_retry is a no-op here."""
    def with_structured_output(self, schema): return self
    def with_retry(self, **kwargs): return self
    def invoke(self, prompt): raise OUTAGE


class Answering:
    def with_structured_output(self, schema): return self
    def invoke(self, prompt): return "fallback answer"


@pytest.fixture
def outage(monkeypatch):
    monkeypatch.setattr(llm, "primary", Failing())
    monkeypatch.setattr(llm, "fallback", Answering())
    monkeypatch.delenv("FORCE_FALLBACK", raising=False)
    monkeypatch.delenv("NO_FALLBACK", raising=False)
    return monkeypatch


def test_outage_falls_back_by_default(outage):
    assert llm.invoke_with_fallback(object, "p") == ("fallback answer", llm.FALLBACK_MODEL)


def test_no_fallback_raises_instead(outage):
    outage.setenv("NO_FALLBACK", "1")
    with pytest.raises(groq.APIConnectionError):
        llm.invoke_with_fallback(object, "p")


def test_force_and_no_fallback_together_is_an_error(outage):
    outage.setenv("NO_FALLBACK", "1")
    outage.setenv("FORCE_FALLBACK", "1")
    with pytest.raises(RuntimeError, match="both set"):
        llm.invoke_with_fallback(object, "p")
