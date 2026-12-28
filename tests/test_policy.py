import pytest

from disputes.assess import (DECIDED, UNVERIFIED_POLICY, VERDICT_ORDER, compute_verdict, decide,
                             finish_requirements)
from disputes.checks import fake_evidence, run_checks
from disputes.classify import Classification


def check(result):
    return {"check": "test", "result": result, "detail": f"{result} detail"}


@pytest.mark.parametrize("results, verdict", [
    ([], "unverified"),
    (["unverified"], "unverified"),                    # no verdict of its own
    (["unavailable"], "evidence_unavailable"),        # missing evidence is not neutral evidence
    (["unavailable", "blocks"], "evidence_unavailable"),   # ranked first: nothing outranks it
    (["supports"], "supported"),
    (["supports", "weakens"], "weakened"),             # most severe wins
    (["supports", "contradicts"], "contradicted"),
    (["weakens", "contradicts", "blocks"], "blocked"),
])
def test_compute_verdict_most_severe_wins(results, verdict):
    assert compute_verdict([check(r) for r in results]) == verdict


def test_decided_covers_every_verdict_but_unverified():
    # evidence_unavailable is decided too: never left to UNVERIFIED_POLICY, which files 10.4 and 13.1
    assert set(VERDICT_ORDER) - set(DECIDED) == {"unverified"}


def test_unverified_policy_covers_every_code_that_reaches_assess():
    codes = set(Classification.model_fields["reason_code"].annotation.__args__) - {"OTHER"}
    assert set(UNVERIFIED_POLICY) == codes


@pytest.mark.parametrize("code, evidence, recommendation, finding", [
    ("12.6", fake_evidence(history={"possible_duplicates": [1]}), "file", "charged twice"),
    ("13.1", fake_evidence(merchant_stats={"by_reason_code": {"13.1": 20}}), "file", "never arrived"),
    ("10.4", fake_evidence(transaction={"channel": "in_person"}), "request_more_info", "in-person purchase"),
    ("10.4", fake_evidence(history={"ce3_eligible": True, "prior_undisputed": [1, 2]}),
     "request_more_info", "CE3.0"),
    ("10.4", fake_evidence(transaction={"fully_refunded": True}), "do_not_file", "refunded"),
    ("10.4", fake_evidence(), "file", "declares the purchase unauthorized"),
    ("12.6", fake_evidence(), "request_more_info", "proof of the other payment"),
    ("13.1", fake_evidence(), "file", "never arrived"),
    ("13.3", fake_evidence(), "request_more_info", "goods themselves"),
    ("10.4", {"error": "not found"}, "request_more_info", "bank records unavailable"),
])
def test_decide(code, evidence, recommendation, finding):
    checks = run_checks(code, evidence)
    got_rec, got_finding = decide(checks, compute_verdict(checks), code)
    assert got_rec == recommendation
    assert finding in got_finding


def test_merchant_evidence_never_becomes_a_gap():
    reqs = [
        {"requirement": "Proof of delivery", "provided_by": "merchant", "status": "not_met"},
        {"requirement": "Card in cardholder's possession", "provided_by": "cardholder", "status": "not_met"},
        {"requirement": "Card-absent", "provided_by": "bank", "status": "met"},
    ]
    finished, gaps = finish_requirements(reqs)
    assert [r["status"] for r in finished] == ["merchant_side", "not_met", "met"]
    assert gaps == ["Card in cardholder's possession"]


@pytest.mark.parametrize("code", sorted(UNVERIFIED_POLICY))
@pytest.mark.parametrize("error", ["bank unavailable: RuntimeError: bank token: invalid_client",
                                   "not found", "no transaction_id on the dispute"])
def test_missing_evidence_is_never_read_as_unverified(code, error):
    """An expired secret must not make the agent recommend filing: for every code, and every
    way evidence goes missing, the verdict says so and a human is asked to look."""
    checks = run_checks(code, {"error": error})
    verdict = compute_verdict(checks)
    recommendation, finding = decide(checks, verdict, code)
    assert verdict == "evidence_unavailable"
    assert recommendation == "request_more_info"
    assert "bank records unavailable" in finding and error in finding
