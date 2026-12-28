"""The agent's side of bank auth: token failures say only the error code, and a gather that
fails (no token, bank refuses, bank down) becomes missing evidence, not a crashed dispute."""
import sys
import traceback
import types
from pathlib import Path

import httpx
import pytest

from disputes import evidence
from disputes.assess import compute_verdict
from disputes.checks import run_checks


class FakeMsal:
    def __init__(self, result):
        self.result, self.scopes = result, None

    def acquire_token_for_client(self, scopes):
        self.scopes = scopes
        return self.result


def test_token_failure_reports_the_code_not_the_description(monkeypatch):
    monkeypatch.setattr(evidence, "_msal", FakeMsal({
        "error": "invalid_client",
        "error_description": "AADSTS7000215: Invalid client secret provided. Trace ID: abc Correlation ID: def"}))
    with pytest.raises(RuntimeError) as e:
        evidence.bank_token()
    assert str(e.value) == "bank token: invalid_client"


def test_token_is_asked_for_the_banks_audience(monkeypatch):
    fake = FakeMsal({"access_token": "t"})
    monkeypatch.setattr(evidence, "_msal", fake)
    monkeypatch.setenv("BANK_AUDIENCE", "api://bank-x")
    assert evidence.bank_token() == "t"
    assert fake.scopes == ["api://bank-x/.default"]


class FakeManagedIdentity:
    """Stands in for azure.identity.ManagedIdentityCredential. CI doesn't install
    azure-identity: evidence.py imports it lazily, so a fake module in sys.modules is what it gets."""
    made = 0

    def __init__(self, **kwargs):
        FakeManagedIdentity.made += 1
        self.kwargs, self.scopes, self.error = kwargs, [], None

    def get_token(self, scope):
        self.scopes.append(scope)
        if self.error:
            raise self.error
        return types.SimpleNamespace(token="mi-token", expires_on=0)


@pytest.fixture
def managed_identity(monkeypatch):
    FakeManagedIdentity.made = 0
    monkeypatch.setitem(sys.modules, "azure.identity",
                        types.SimpleNamespace(ManagedIdentityCredential=FakeManagedIdentity))
    monkeypatch.setattr(evidence, "_managed_identity", None)
    monkeypatch.setattr(evidence, "_msal", None)
    monkeypatch.setenv("USE_MANAGED_IDENTITY", "1")
    monkeypatch.setenv("AGENT_IDENTITY_CLIENT_ID", "id-of-the-identity")
    monkeypatch.setenv("BANK_AUDIENCE", "api://bank-x")
    # Nothing for MSAL to use: if the managed-identity path fell through, it would KeyError
    for name in ("AGENT_CLIENT_ID", "AGENT_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)


def test_managed_identity_needs_no_secret_and_asks_for_the_banks_audience(managed_identity):
    assert evidence.bank_token() == "mi-token"
    assert evidence._managed_identity.scopes == ["api://bank-x/.default"]
    # User-assigned: without its client ID, Azure would look for a system-assigned one
    assert evidence._managed_identity.kwargs == {"client_id": "id-of-the-identity"}
    assert evidence._msal is None                       # the secret path never ran


def test_managed_identity_credential_is_built_once(managed_identity):
    """Its token cache lives on the instance: one per call would hit the endpoint every time."""
    for _ in range(3):
        evidence.bank_token()
    assert FakeManagedIdentity.made == 1
    assert len(evidence._managed_identity.scopes) == 3


def test_managed_identity_failure_reports_the_class_not_the_message(managed_identity):
    evidence.bank_token()
    evidence._managed_identity.error = type("ClientAuthenticationError", (Exception,), {})(
        "AADSTS700016: Application not found. Trace ID: abc Correlation ID: def")
    with pytest.raises(RuntimeError) as e:
        evidence.bank_token()
    assert str(e.value) == "bank token: managed identity: ClientAuthenticationError"
    assert e.value.__cause__ is None and e.value.__suppress_context__   # message not in the traceback
    assert "AADSTS" not in "".join(traceback.format_exception(e.value))


def test_without_the_flag_it_uses_the_client_secret(managed_identity, monkeypatch):
    monkeypatch.delenv("USE_MANAGED_IDENTITY")
    monkeypatch.setattr(evidence, "_msal", FakeMsal({"access_token": "secret-path"}))
    assert evidence.bank_token() == "secret-path"
    assert FakeManagedIdentity.made == 0


def test_no_credential_chains():
    """DefaultAzureCredential (or any chain) would quietly fall back to whatever works, your
    own az login included. The source must not mention one, let alone use it."""
    source = (Path(evidence.__file__)).read_text()
    assert "DefaultAzureCredential(" not in source and "ChainedTokenCredential" not in source


def refused():
    request = httpx.Request("POST", "http://bank:8000/mcp")
    error = httpx.HTTPStatusError("Client error '401 Unauthorized'", request=request,
                                  response=httpx.Response(401, request=request))
    return ExceptionGroup("unhandled errors in a TaskGroup", [ExceptionGroup("inner", [error])])


@pytest.mark.parametrize("failure, shown", [
    (RuntimeError("bank token: invalid_client"), "RuntimeError: bank token: invalid_client"),
    (refused(), "HTTPStatusError: Client error '401 Unauthorized'"),       # unwrapped from MCP's task groups
    (httpx.ConnectError("connection refused"), "ConnectError: connection refused"),
])
def test_failed_gather_is_missing_evidence_not_a_crash(monkeypatch, failure, shown):
    def gather(*args):
        raise failure
    monkeypatch.setattr(evidence, "run_async", gather)
    out = evidence.gather_evidence({"transaction_id": "txn-1", "received_at": "t", "dispute_id": "d"}, {})
    assert out["evidence"] == {"error": f"bank unavailable: {shown}"}
    # and from there, the verdict says what happened
    assert compute_verdict(run_checks("10.4", out["evidence"])) == "evidence_unavailable"
