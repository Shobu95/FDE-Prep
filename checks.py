# Policy thresholds: business decisions, kept visible and in one place
MERCHANT_PATTERN_MIN = 5      # this many 13.1 disputes in the window = a pattern
SERIAL_DISPUTER_MIN = 3       # this many disputes in a year = flag for review


def run_checks(reason_code: str, evidence: dict) -> list[dict]:
    if "error" in evidence:
        return [{"check": "evidence", "result": "unavailable", "detail": evidence["error"]}]

    t, h, p, m = (evidence[k] for k in ("transaction", "history", "prior_disputes", "merchant_stats"))
    checks = []

    # Applies to every code
    if t["fully_refunded"]:
        checks.append({"check": "refund", "result": "blocks",
                       "detail": "Transaction already fully refunded; nothing left to dispute"})

    if reason_code == "10.4":
        if t["channel"] == "in_person":
            checks.append({"check": "channel", "result": "contradicts",
                           "detail": "Claim is card-absent fraud, but the transaction was in person"})
        if h["ce3_eligible"]:
            checks.append({"check": "ce3", "result": "weakens",
                           "detail": f"{len(h['prior_undisputed'])} prior undisputed purchases at this merchant "
                                     "(120-365 days): CE3.0 lets the merchant rebut the fraud claim"})

    if reason_code == "12.6":
        duplicates = h["possible_duplicates"]
        if duplicates:
            checks.append({"check": "duplicate", "result": "supports",
                           "detail": f"{len(duplicates)} charge(s) for the same amount within 10 minutes"})
        else:
            # Absence isn't a contradiction: 12.6 also covers paying by other means (cash,
            # another card), which this card's history can't show
            checks.append({"check": "duplicate", "result": "unverified",
                           "detail": "No same-amount charge within 10 minutes on this card; "
                                     "if paid by other means, the cardholder must provide proof"})

    if reason_code == "13.1":
        not_received = m["by_reason_code"].get("13.1", 0)
        if not_received >= MERCHANT_PATTERN_MIN:
            checks.append({"check": "merchant_pattern", "result": "supports",
                           "detail": f"Merchant has {not_received} non-delivery (13.1) disputes in the window"})

    # Applies to every code
    if p["count_last_365_days"] >= SERIAL_DISPUTER_MIN:
        checks.append({"check": "serial_disputer", "result": "weakens",
                       "detail": f"Cardholder opened {p['count_last_365_days']} disputes in the last 365 days"})

    return checks


def fake_evidence(**overrides):
    ev = {
        "transaction": {"channel": "online", "fully_refunded": False},
        "history": {"possible_duplicates": [], "prior_undisputed": [], "ce3_eligible": False},
        "prior_disputes": {"count_last_365_days": 0},
        "merchant_stats": {"by_reason_code": {}},
    }
    for section, fields in overrides.items():
        ev[section].update(fields)
    return ev


if __name__ == "__main__":
    print(run_checks("12.6", fake_evidence(transaction={"channel": "in_person"})))

    # Negative tests: checks that must NOT fire (or fire softly)
    print("12.6, no duplicate:",
          run_checks("12.6", fake_evidence()))

    print("13.1, only 2 merchant disputes:",
          run_checks("13.1", fake_evidence(merchant_stats={"by_reason_code": {"13.1": 2}})))

    print("clean 10.4:",
          run_checks("10.4", fake_evidence()))