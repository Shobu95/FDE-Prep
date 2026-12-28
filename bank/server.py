import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import anyio
import jwt
from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError
from mcp.server.fastmcp import FastMCP
from starlette.responses import JSONResponse

DB = Path(__file__).parent / "bank.db"
NOW = datetime(2026, 11, 1, tzinfo=timezone.utc)   # same as seed.py: the seeded data is frozen at this date
# Loopback by default, so a local run isn't reachable from the network. The container sets
# BANK_HOST=0.0.0.0: inside it, 127.0.0.1 means that container only, and the agent couldn't connect
mcp = FastMCP("bank", host=os.environ.get("BANK_HOST", "127.0.0.1"),
              port=int(os.environ.get("BANK_PORT", "8000")))

# ---------------------------------------------------------------------------
# Auth: every request carries an Entra ID app token, checked five ways
#   signature (Microsoft's published keys)  stops forged tokens
#   iss = this tenant, v2.0                 stops tokens from another directory
#   aud = this bank                         stops a real token for another API being replayed here
#   exp                                     stops old, stolen tokens
#   roles contains Bank.Read                stops apps in the tenant that were never granted access
# ---------------------------------------------------------------------------

log = logging.getLogger("bank.auth")

TENANT = os.environ["AZURE_TENANT_ID"]
# v2 tokens carry the bank's client ID as aud even when the api:// URI was requested
AUDIENCES = [os.environ["BANK_CLIENT_ID"], os.environ["BANK_AUDIENCE"]]
ISSUER = f"https://login.microsoftonline.com/{TENANT}/v2.0"
JWKS = PyJWKClient(f"https://login.microsoftonline.com/{TENANT}/discovery/v2.0/keys")
REQUIRED_ROLE = "Bank.Read"


def verify(token: str) -> dict:
    key = JWKS.get_signing_key_from_jwt(token).key        # cached after the first fetch
    claims = jwt.decode(
        token, key,
        # Fixed, never taken from the token: otherwise a forged token says "alg": "none"
        # (or HS256 keyed with our public key) and skips the signature check
        algorithms=["RS256"],
        audience=AUDIENCES, issuer=ISSUER,
        # PyJWT checks exp only if it's present: require it, or a token without one never expires
        options={"require": ["exp", "iss", "aud"]},
    )
    if REQUIRED_ROLE not in claims.get("roles", []):
        raise PermissionError(f"app {claims.get('azp')} lacks role {REQUIRED_ROLE}")
    return claims


def deny(status: int):
    """The same body for every 401, whichever check failed: naming the check would tell a
    forger what to fix. The reason goes to the bank's log instead."""
    body, challenge = {
        401: ({"error": "invalid token"}, 'Bearer error="invalid_token"'),
        403: ({"error": "forbidden"}, 'Bearer error="insufficient_scope"'),
        503: ({"error": "unavailable"}, None),
    }[status]
    return JSONResponse(body, status, headers={"WWW-Authenticate": challenge} if challenge else None)


class BearerAuth:
    """Plain ASGI middleware, so MCP's streaming responses pass through untouched (Starlette's
    BaseHTTPMiddleware is known to interfere with streaming). Lifespan events pass straight
    through, so the MCP session manager still starts and stops."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        auth = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
        scheme, _, token = auth.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            log.warning("401: no bearer token")
            return await deny(401)(scope, receive, send)
        try:
            # In a worker thread: fetching Microsoft's keys is blocking I/O, and would stall
            # every other request on this event loop while it runs
            await anyio.to_thread.run_sync(verify, token.strip())
        except PyJWKClientConnectionError as e:     # our outage, not the caller's fault
            log.error("503: can't fetch Entra signing keys: %s", e)
            return await deny(503)(scope, receive, send)
        except jwt.PyJWTError as e:
            log.warning("401: %s: %s", type(e).__name__, e)
            return await deny(401)(scope, receive, send)
        except PermissionError as e:
            log.warning("403: %s", e)
            return await deny(403)(scope, receive, send)
        await self.app(scope, receive, send)

def query(sql: str, params: tuple = ()) -> list[dict]:
    with sqlite3.connect(DB) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql, params)]


@mcp.tool()
def get_transaction(transaction_id: str) -> dict:
    """Look up one card transaction by ID: amount, merchant (ID and name), time,
    channel (online or in_person), status, and any refunds issued against it."""
    # LEFT JOIN: a transaction whose merchant isn't on file is still found, with no name
    rows = query("""
        SELECT t.*, m.name AS merchant_name
        FROM transactions t LEFT JOIN merchants m ON m.id = t.merchant_id
        WHERE t.id = ?""", (transaction_id,))
    if not rows:
        return {"error": "not found"}
    refunds = query("SELECT * FROM transactions WHERE refund_of = ? ORDER BY timestamp", (transaction_id,))
    txn = rows[0]
    refunded = round(sum(abs(r["amount"]) for r in refunds), 2)   # refunds are stored as negative amounts
    return {**txn, "refunds": refunds, "fully_refunded": refunded >= round(abs(txn["amount"]), 2)}


@mcp.tool()
def get_card_merchant_history(transaction_id: str) -> dict:
    """For a transaction, look at the same card's other charges at the same merchant.
    Returns possible duplicates (same amount within 10 minutes) and prior purchases
    120-365 days earlier that were never disputed (Visa CE3.0 evidence)."""
    rows = query("SELECT * FROM transactions WHERE id = ?", (transaction_id,))
    if not rows:
        return {"error": "not found"}
    txn = rows[0]
    when = datetime.fromisoformat(txn["timestamp"])

    others = query("""
        SELECT t.*, EXISTS (SELECT 1 FROM disputes d WHERE d.transaction_id = t.id) AS disputed
        FROM transactions t
        WHERE t.card_id = ? AND t.merchant_id = ? AND t.id <> ?
        ORDER BY t.timestamp""", (txn["card_id"], txn["merchant_id"], transaction_id))

    possible_duplicates, prior_undisputed = [], []
    for o in others:
        gap = when - datetime.fromisoformat(o["timestamp"])          # positive = o happened earlier
        disputed = o.pop("disputed")
        if o["amount"] == txn["amount"] and abs(gap) <= timedelta(minutes=10):
            possible_duplicates.append(o)
        if timedelta(days=120) <= gap <= timedelta(days=365) and not disputed:
            prior_undisputed.append(o)

    return {
        "card_id": txn["card_id"],
        "merchant_id": txn["merchant_id"],
        "possible_duplicates": possible_duplicates,
        "prior_undisputed": prior_undisputed,
        "ce3_eligible": len(prior_undisputed) >= 2,
    }


@mcp.tool()
def get_prior_disputes(card_id: str) -> dict:
    """Every dispute ever opened on this card, newest first, plus how many were opened in the last 365 days."""
    if not query("SELECT 1 FROM cardholders WHERE id = ?", (card_id,)):
        return {"error": "not found"}
    disputes = query("SELECT * FROM disputes WHERE card_id = ? ORDER BY opened_at DESC", (card_id,))
    cutoff = NOW - timedelta(days=365)
    return {
        "card_id": card_id,
        "disputes": disputes,
        "count_last_365_days": sum(datetime.fromisoformat(d["opened_at"]) >= cutoff for d in disputes),
    }


@mcp.tool()
def get_merchant_dispute_stats(transaction_id: str, as_of: str, days: int = 30) -> dict:
    """Disputes filed by all cardholders against this transaction's merchant,
    in the `days` before `as_of` (ISO timestamp of when the dispute is being
    decided). A high count of non-delivery disputes suggests the merchant is failing."""
    rows = query("SELECT * FROM transactions WHERE id = ?", (transaction_id,))
    if not rows:
        return {"error": "not found"}
    try:
        as_of_dt = datetime.fromisoformat(as_of)
    except ValueError:
        return {"error": f"as_of is not an ISO timestamp: {as_of!r}"}
    if as_of_dt.tzinfo is None:
        as_of_dt = as_of_dt.replace(tzinfo=timezone.utc)
    # Stored timestamps are UTC isoformat strings; normalise both bounds to the same format so they compare as strings
    end_dt = as_of_dt.astimezone(timezone.utc)
    end = end_dt.replace(microsecond=0).isoformat()
    start = (end_dt - timedelta(days=days)).isoformat()
    merchant_id = rows[0]["merchant_id"]

    by_code = query("""
        SELECT reason_code, COUNT(*) AS n FROM disputes
        WHERE merchant_id = ? AND opened_at BETWEEN ? AND ?
        GROUP BY reason_code ORDER BY n DESC""", (merchant_id, start, end))
    distinct_cards = query("""
        SELECT COUNT(DISTINCT card_id) AS n FROM disputes
        WHERE merchant_id = ? AND opened_at BETWEEN ? AND ?""", (merchant_id, start, end))[0]["n"]

    return {
        "merchant_id": merchant_id,
        "as_of": end,
        "window_days": days,
        "disputes": sum(r["n"] for r in by_code),
        "distinct_cards": distinct_cards,
        "by_reason_code": {r["reason_code"]: r["n"] for r in by_code},
    }


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")
    # Host and port from BANK_HOST/BANK_PORT, as before: loopback locally, 0.0.0.0 in the container
    uvicorn.run(BearerAuth(mcp.streamable_http_app()), host=mcp.settings.host, port=mcp.settings.port)
