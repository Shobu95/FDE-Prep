import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from mcp.server.fastmcp import FastMCP

DB = Path(__file__).parent / "bank.db"
NOW = datetime(2026, 11, 1, tzinfo=timezone.utc)   # same as seed.py: the seeded data is frozen at this date
# Loopback by default, so a local run isn't reachable from the network. The container sets
# BANK_HOST=0.0.0.0: inside it, 127.0.0.1 means that container only, and the agent couldn't connect
mcp = FastMCP("bank", host=os.environ.get("BANK_HOST", "127.0.0.1"),
              port=int(os.environ.get("BANK_PORT", "8000")))

def query(sql: str, params: tuple = ()) -> list[dict]:
    with sqlite3.connect(DB) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql, params)]


@mcp.tool()
def get_transaction(transaction_id: str) -> dict:
    """Look up one card transaction by ID: amount, merchant, time,
    channel (online or in_person), status, and any refunds issued against it."""
    rows = query("SELECT * FROM transactions WHERE id = ?", (transaction_id,))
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
    mcp.run(transport="streamable-http")
