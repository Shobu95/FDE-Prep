"""The bank's token checks, each one alone, with tokens signed by a local RSA key standing in
for Microsoft's. No Entra ID, no network.

The live test with a real Microsoft Graph token is refused at the signature (Graph tokens
can't be verified outside Graph) and would be again at the issuer (v1), so it never reaches
the audience check. These tests break exactly one rule per token, so each check is shown
to work by itself, the audience check included."""
import base64
import hashlib
import hmac
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.exceptions import PyJWKClientConnectionError
from starlette.testclient import TestClient

spec = importlib.util.spec_from_file_location("bank_server", Path(__file__).parent.parent / "bank" / "server.py")
bank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank)

MICROSOFT = rsa.generate_private_key(public_exponent=65537, key_size=2048)   # stands in for Entra ID's key
ATTACKER = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeJWKS:
    """Returns 'Microsoft's' public key, as PyJWKClient would after fetching the key set."""
    def __init__(self, fail=False):
        self.fail = fail

    def get_signing_key_from_jwt(self, token):
        if self.fail:
            raise PyJWKClientConnectionError("network down")
        return SimpleNamespace(key=MICROSOFT.public_key())


@pytest.fixture(autouse=True)
def fake_keys(monkeypatch):
    monkeypatch.setattr(bank, "JWKS", FakeJWKS())


def claims(**changes):
    now = int(time.time())
    c = {"aud": bank.AUDIENCES[0], "iss": bank.ISSUER, "exp": now + 3600, "iat": now,
         "roles": ["Bank.Read"], "azp": "agent-client-id", "ver": "2.0"}
    c.update(changes)
    return {k: v for k, v in c.items() if v is not None}     # None: leave the claim out


def token(key=MICROSOFT, **changes):
    return jwt.encode(claims(**changes), key, algorithm="RS256", headers={"kid": "k1"})


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


# ---------------------------------------------------------------------------
# verify(): one broken rule per token
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("aud", [bank.AUDIENCES[0], bank.AUDIENCES[1]])
def test_valid_token_passes_with_either_audience_form(aud):
    assert bank.verify(token(aud=aud))["roles"] == ["Bank.Read"]


@pytest.mark.parametrize("why, tok, error", [
    # Right tenant, right signature, right issuer: only the audience is wrong. The Graph case
    # the live test can't isolate
    ("another API's token", lambda: token(aud="https://graph.microsoft.com"), jwt.InvalidAudienceError),
    ("another tenant", lambda: token(iss="https://login.microsoftonline.com/someone-else/v2.0"), jwt.InvalidIssuerError),
    ("v1 token from this tenant", lambda: token(iss=f"https://sts.windows.net/{bank.TENANT}/"), jwt.InvalidIssuerError),
    ("expired", lambda: token(exp=int(time.time()) - 60), jwt.ExpiredSignatureError),
    ("no exp at all", lambda: token(exp=None), jwt.MissingRequiredClaimError),
    ("no aud at all", lambda: token(aud=None), jwt.MissingRequiredClaimError),
    ("forged: signed with another key", lambda: token(key=ATTACKER), jwt.InvalidSignatureError),
])
def test_each_check_refuses_on_its_own(why, tok, error):
    with pytest.raises(error):
        bank.verify(tok())


@pytest.mark.parametrize("roles", [None, [], ["Bank.Write"], ["bank.read"]])
def test_missing_role_is_a_permission_error(roles):
    with pytest.raises(PermissionError, match="Bank.Read"):
        bank.verify(token(roles=roles))


def test_alg_none_is_refused():
    """The classic: a token that names no algorithm, so has no signature to check."""
    header = b64(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    forged = f"{header}.{b64(json.dumps(claims()).encode())}."
    with pytest.raises(jwt.InvalidAlgorithmError):
        bank.verify(forged)


def test_hs256_keyed_with_the_public_key_is_refused():
    """Algorithm confusion: sign with HMAC, using the bank's public key (which anyone can
    fetch) as the secret. A verifier that let the token pick its algorithm would accept it."""
    public_pem = MICROSOFT.public_key().public_bytes(serialization.Encoding.PEM,
                                                     serialization.PublicFormat.SubjectPublicKeyInfo)
    signing_input = f"{b64(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())}.{b64(json.dumps(claims()).encode())}"
    sig = b64(hmac.new(public_pem, signing_input.encode(), hashlib.sha256).digest())
    with pytest.raises(jwt.InvalidAlgorithmError):
        bank.verify(f"{signing_input}.{sig}")


# ---------------------------------------------------------------------------
# BearerAuth: the HTTP answers
# ---------------------------------------------------------------------------

async def inner(scope, receive, send):
    """Stands in for the MCP app: answers lifespan, and 200 to any request that gets here."""
    if scope["type"] == "lifespan":
        while (await receive())["type"] != "lifespan.shutdown":
            await send({"type": "lifespan.startup.complete"})
        return await send({"type": "lifespan.shutdown.complete"})
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"reached MCP"})


@pytest.fixture
def client():
    with TestClient(bank.BearerAuth(inner)) as c:     # `with`: lifespan has to pass through too
        yield c


def call(client, authorization=None):
    return client.post("/mcp", headers={"Authorization": authorization} if authorization else {})


@pytest.mark.parametrize("authorization", [
    None,                                                       # no header
    "Bearer garbage",
    "Bearer ",                                                  # scheme, no token
    "Basic dXNlcjpwYXNz",                                       # wrong scheme
    "Bearer " + token(aud="https://graph.microsoft.com"),       # wrong audience
    "Bearer " + token(iss="https://sts.windows.net/x/"),        # wrong issuer
    "Bearer " + token(exp=int(time.time()) - 60),               # expired
    "Bearer " + token(key=ATTACKER),                            # forged
])
def test_every_401_looks_the_same(client, authorization):
    r = call(client, authorization)
    assert (r.status_code, r.json()) == (401, {"error": "invalid token"})
    assert r.text != "reached MCP"


def test_401_responses_are_identical_whichever_check_failed(client):
    answers = {(r.status_code, r.text, r.headers.get("www-authenticate"))
               for r in (call(client, "Bearer garbage"),
                         call(client, "Bearer " + token(aud="https://graph.microsoft.com")),
                         call(client, "Bearer " + token(key=ATTACKER)))}
    assert len(answers) == 1


def test_valid_token_without_the_role_is_403(client):
    r = call(client, "Bearer " + token(roles=["Something.Else"]))
    assert (r.status_code, r.json()) == (403, {"error": "forbidden"})


def test_valid_token_reaches_mcp(client):
    for scheme in ("Bearer", "bearer"):                         # the scheme is case-insensitive
        r = call(client, f"{scheme} {token()}")
        assert (r.status_code, r.text) == (200, "reached MCP")


def test_key_fetch_outage_is_503_not_the_callers_fault(client, monkeypatch):
    monkeypatch.setattr(bank, "JWKS", FakeJWKS(fail=True))
    assert call(client, "Bearer " + token()).status_code == 503
