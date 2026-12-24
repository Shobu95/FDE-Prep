import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB = Path("bank/bank.db")
rng = random.Random(42)                     # seeded: same "random" data every run
NOW = datetime(2026, 11, 1, tzinfo=timezone.utc)

SCHEMA = """
CREATE TABLE cardholders (id TEXT PRIMARY KEY, name TEXT, card_last4 TEXT);
CREATE TABLE merchants   (id TEXT PRIMARY KEY, name TEXT, category TEXT);
CREATE TABLE transactions (
    id TEXT PRIMARY KEY, card_id TEXT, merchant_id TEXT,
    amount REAL, currency TEXT, timestamp TEXT,
    channel TEXT CHECK (channel IN ('online', 'in_person')),
    status  TEXT CHECK (status  IN ('settled', 'refunded')),
    refund_of TEXT
);
CREATE TABLE disputes (
    id TEXT PRIMARY KEY, card_id TEXT, merchant_id TEXT,
    transaction_id TEXT, reason_code TEXT, opened_at TEXT, outcome TEXT
);
"""

def txn(db, id, card, merchant, amount, when, channel="online", status="settled", refund_of=None):
    db.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)",
               (id, card, merchant, amount, "USD", when.isoformat(), channel, status, refund_of))

def dispute(db, id, card, merchant, txn_id, reason_code, opened_at, outcome):
    db.execute("INSERT INTO disputes VALUES (?,?,?,?,?,?,?)",
               (id, card, merchant, txn_id, reason_code, opened_at.isoformat(), outcome))


def scenario_duplicate(db):
    # 12.6 holds: two identical charges a minute apart
    db.execute("INSERT INTO cardholders VALUES ('card-dup', 'Ayesha Khan', '4417')")
    t = NOW - timedelta(days=3)
    txn(db, "txn-dup-1", "card-dup", "m-bistro", 48.50, t, channel="in_person")
    txn(db, "txn-dup-2", "card-dup", "m-bistro", 48.50, t + timedelta(minutes=1), channel="in_person")

def scenario_fake_online(db):
    # card-absent fraud (10.4) claim is contradicted: the charge was made in person
    db.execute("INSERT INTO cardholders VALUES ('card-fake', 'Ayesha Khan', '4417')")
    t = NOW - timedelta(days=2)
    txn(db, "txn-fake-1", "card-fake", "m-bistro", 48.50, t, channel="in_person")

def scenario_ce3(db):
    # cardholder has a history with this merchant: 3 older undisputed online charges, then a new one.
    # txn-ce3-1 is the charge being disputed now, so no dispute row for it: the pipeline files that one.
    db.execute("INSERT INTO cardholders VALUES ('card-ce3', 'Ayesha Khan', '4417')")
    for i, days in enumerate([280, 200, 150], 1):
        txn(db, f"txn-ce3-old-{i}", "card-ce3", "m-bistro", 48.50, NOW - timedelta(days=days), channel="online")
    txn(db, "txn-ce3-1", "card-ce3", "m-bistro", 48.50, NOW - timedelta(days=1), channel="online")

def scenario_refunded(db):
    # 12.9 holds: a cardholder reports a charge that was refunded
    db.execute("INSERT INTO cardholders VALUES ('card-refund', 'Ayesha Khan', '4417')")
    t = NOW - timedelta(days=1)
    txn(db, "txn-refund-1", "card-refund", "m-bistro", 48.50, t, channel="online")
    txn(db, "txn-refund-2", "card-refund", "m-bistro", -48.50, t + timedelta(hours=1), channel="online", status="refunded", refund_of="txn-refund-1")

def scenario_bad_merchant(db):
    # 13.1 pattern: many cardholders report non-delivery from one merchant
    for i in range(20):
        card = f"card-ghost-{i:02d}"
        db.execute("INSERT INTO cardholders VALUES (?,?,?)",
                   (card, f"{rng.choice(FIRST)} {rng.choice(LAST)}", f"{rng.randint(0, 9999):04d}"))
        days_ago = rng.randint(5, 30)
        t = NOW - timedelta(days=days_ago, minutes=rng.randint(0, 1439))
        txn(db, f"txn-ghost-{i:02d}", card, "m-ghostshop", round(rng.uniform(20, 200), 2), t, channel="online")
        dispute(db, f"dispute-ghost-{i:02d}", card, "m-ghostshop", f"txn-ghost-{i:02d}", "13.1",
                t + timedelta(days=rng.randint(1, days_ago - 1)), outcome=None)
    # the card whose dispute we're evaluating: one online txn at m-ghostshop, no dispute (it's being filed now)
    db.execute("INSERT INTO cardholders VALUES ('card-bad', 'Ayesha Khan', '4417')")
    txn(db, "txn-bad-1", "card-bad", "m-ghostshop", 48.50, NOW - timedelta(days=1), channel="online")

def scenario_high_value(db):
    # four-eyes: disputes of $500+ need two approvals. Two $1,200 online purchases at the
    # ghost shop, never delivered: one for approve + approve, one for approve + reject.
    # No rng here, so every other scenario's "random" data stays the same
    db.execute("INSERT INTO cardholders VALUES ('card-high', 'Ayesha Khan', '4417')")
    txn(db, "txn-high-1", "card-high", "m-ghostshop", 1200.00, NOW - timedelta(days=2), channel="online")
    txn(db, "txn-high-2", "card-high", "m-ghostshop", 1200.00, NOW - timedelta(days=1), channel="online")

MERCHANTS = [
    ("m-bistro",       "Corner Bistro",     "restaurant"),     # used by the scenarios
    ("m-ghostshop",    "GhostShop Online", "ecommerce"),      # used by the scenarios
    ("m-grocer",       "FreshMart",         "grocery"),
    ("m-fuel",         "Metro Fuel",        "fuel"),
    ("m-coffee",       "Bean There Cafe",   "restaurant"),
    ("m-electro",      "VoltTech",          "electronics"),
    ("m-stream",       "StreamFlix",        "subscription"),
    ("m-ride",         "QuickRide",         "transport"),
    ("m-air",          "Coastline Airways", "travel"),
    ("m-pharmacy",     "CityCare Pharmacy", "health"),
]

FIRST = ["Omar", "Lena", "Ravi", "Mei", "Tom", "Sofia", "Yusuf", "Hana", "Leo", "Nadia"]
LAST  = ["Ali", "Chen", "Patel", "Garcia", "Smith", "Haddad", "Kim", "Okafor", "Rossi", "Ivanova"]

def background(db):
    db.executemany("INSERT INTO merchants VALUES (?,?,?)", MERCHANTS)

    cards = [f"card-{i:03d}" for i in range(1, 21)]
    db.executemany("INSERT INTO cardholders VALUES (?,?,?)",
                   [(c, f"{rng.choice(FIRST)} {rng.choice(LAST)}", f"{rng.randint(0, 9999):04d}") for c in cards])

    for i in range(1, 301):
        when = NOW - timedelta(seconds=rng.randint(0, 180 * 24 * 3600))
        txn(db, f"txn-bg-{i:03d}", rng.choice(cards), rng.choice(MERCHANTS)[0],
            round(rng.uniform(3, 400), 2), when, channel=rng.choice(["online", "in_person"]))

if __name__ == "__main__":
    DB.parent.mkdir(exist_ok=True)
    DB.unlink(missing_ok=True)              # wipe-then-rebuild, like ingest.py
    with sqlite3.connect(DB) as db:
        db.executescript(SCHEMA)
        background(db)
        scenario_duplicate(db)
        scenario_fake_online(db)
        scenario_ce3(db)
        scenario_refunded(db)
        scenario_bad_merchant(db)
        scenario_high_value(db)
    for table in ("cardholders", "merchants", "transactions", "disputes"):
        print(f"{table:<13}{db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]}")
    db.close()