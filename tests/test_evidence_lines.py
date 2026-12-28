"""The evidence a person reads: the merchant by name, and the line that decided the verdict."""
import sqlite3

import pytest

from disputes.assess import EVIDENCE_LINE, compute_verdict, deciding_line, summarize_evidence
from bank import seed, server
from disputes.checks import run_checks


def evidence(txn=None, **overrides):
    ev = {
        "transaction": {"amount": 48.5, "currency": "USD", "merchant_id": "m-bistro",
                        "merchant_name": "Corner Bistro", "channel": "online",
                        "timestamp": "2026-10-30T00:00:00+00:00", "fully_refunded": False, **(txn or {})},
        "history": {"possible_duplicates": [], "prior_undisputed": [], "ce3_eligible": False},
        "prior_disputes": {"count_last_365_days": 0},
        "merchant_stats": {"disputes": 0, "distinct_cards": 0, "window_days": 30, "by_reason_code": {},
                           "as_of": "2026-11-01T00:00:00+00:00"},
    }
    for section, fields in overrides.items():
        ev[section].update(fields)
    return ev


# Every check that can set a verdict, on evidence that makes it
DECIDERS = {
    "channel": ("10.4", evidence({"channel": "in_person"}), "How it was paid: in person"),
    "refund": ("13.3", evidence({"fully_refunded": True}), "Refunded: yes"),
    "duplicate": ("12.6", evidence(history={"possible_duplicates": [{}]}), "Possible duplicates: 1"),
    "ce3": ("10.4", evidence(history={"prior_undisputed": [{}, {}], "ce3_eligible": True}),
            "Prior undisputed purchases at this merchant (120–365 days): 2, CE3.0 eligible: yes"),
    "merchant_pattern": ("13.1", evidence(merchant_stats={"disputes": 20, "distinct_cards": 20,
                                                          "by_reason_code": {"13.1": 20}}),
                         "Merchant: 20 disputes from 20 cards in the 30 days before "
                         "2026-11-01T00:00:00+00:00, by code: {'13.1': 20}"),
    "serial_disputer": ("13.3", evidence(prior_disputes={"count_last_365_days": 4}),
                        "Cardholder disputes in last 365 days: 4"),
}


@pytest.mark.parametrize("check", EVIDENCE_LINE)
def test_the_deciding_line_is_the_one_the_check_read(check):
    code, ev, line = DECIDERS[check]
    checks = run_checks(code, ev)
    assert [c["check"] for c in checks] == [check]
    case = {"checks": checks, "verdict": compute_verdict(checks)}
    assert deciding_line(case, summarize_evidence(ev)) == line


def test_nothing_decided_means_no_deciding_line():
    ev = evidence()
    assert deciding_line({"checks": run_checks("10.4", ev), "verdict": "unverified"}, summarize_evidence(ev)) is None


def test_merchant_shown_by_name_or_by_id_from_an_older_bank():
    assert " at Corner Bistro, " in summarize_evidence(evidence())[0]
    assert " at m-bistro, " in summarize_evidence(evidence({"merchant_name": None}))[0]


def test_the_bank_returns_the_merchant_name(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DB", tmp_path / "bank.db")
    with sqlite3.connect(server.DB) as db:
        db.executescript(seed.SCHEMA)
        db.execute("INSERT INTO merchants VALUES ('m-bistro', 'Corner Bistro', 'restaurant')")
        seed.txn(db, "known", "c", "m-bistro", 48.5, seed.NOW)
        seed.txn(db, "orphan", "c", "m-gone", 48.5, seed.NOW)
    assert server.get_transaction("known")["merchant_name"] == "Corner Bistro"
    orphan = server.get_transaction("orphan")          # still found, just nameless
    assert (orphan["merchant_id"], orphan["merchant_name"]) == ("m-gone", None)
