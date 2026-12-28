import pytest

from disputes.llm import FALLBACK_MODEL, PRIMARY_MODEL
from disputes.review import FOUR_EYES_THRESHOLD, review_error, route_after_review


def state(amount, *reviews, classify_model=PRIMARY_MODEL, case_model=PRIMARY_MODEL, evidence=None):
    return {
        "reviews": [{"decision": d, "actor": a} for d, a in reviews],
        "evidence": evidence if evidence is not None else {"transaction": {"amount": amount}},
        "classify_model": classify_model,
        "case_file": {"model": case_model},
    }


AYESHA, BILAL = ("approve", "ayesha"), ("approve", "bilal")


def test_threshold_is_500():
    assert FOUR_EYES_THRESHOLD == 500.0


@pytest.mark.parametrize("amount, reviews, route", [
    (48.50, [AYESHA], "file_dispute"),                       # under $500: one approval
    (499.99, [AYESHA], "file_dispute"),
    (500.00, [AYESHA], "supervisor_review"),                 # $500 or more: two
    (1200.00, [AYESHA], "supervisor_review"),
    (1200.00, [AYESHA, BILAL], "file_dispute"),
    (48.50, [("reject", "ayesha")], "reject"),               # under $500, one reject closes it
    (1200.00, [("reject", "ayesha")], "supervisor_review"),  # $500 or more: still two, whatever the first said
    (1200.00, [("reject", "ayesha"), ("reject", "bilal")], "reject"),
    (1200.00, [("reject", "ayesha"), BILAL], "escalate"),    # disagreement, in either order
    (1200.00, [AYESHA, ("reject", "bilal")], "escalate"),    # approve + reject
])
def test_routing_by_amount_and_decisions(amount, reviews, route):
    assert route_after_review(state(amount, *reviews)) == route


@pytest.mark.parametrize("first", [AYESHA, ("reject", "ayesha")])
def test_missing_amount_fails_safe_to_two_reviews(first):
    s = state(None, first, evidence={"error": "not found"})
    assert route_after_review(s) == "supervisor_review"


@pytest.mark.parametrize("classify_model, case_model", [
    (FALLBACK_MODEL, PRIMARY_MODEL),
    (PRIMARY_MODEL, FALLBACK_MODEL),
    (FALLBACK_MODEL, FALLBACK_MODEL),
])
def test_fallback_model_needs_two_reviews_at_any_amount(classify_model, case_model):
    rejected = state(48.50, ("reject", "ayesha"), classify_model=classify_model, case_model=case_model)
    assert route_after_review(rejected) == "supervisor_review"
    one = state(48.50, AYESHA, classify_model=classify_model, case_model=case_model)
    two = state(48.50, AYESHA, BILAL, classify_model=classify_model, case_model=case_model)
    assert route_after_review(one) == "supervisor_review"
    assert route_after_review(two) == "file_dispute"


def test_disputes_from_before_models_were_recorded_route_as_primary():
    s = {**state(48.50, AYESHA), "classify_model": None, "case_file": {}}
    assert route_after_review(s) == "file_dispute"


@pytest.mark.parametrize("review, reviewed, refused", [
    ({"decision": "approve", "actor": "bilal"}, {"ayesha"}, False),
    ({"decision": "approve", "actor": "ayesha"}, {"ayesha"}, True),    # same person twice
    ({"decision": "reject", "actor": "ayesha"}, {"ayesha"}, True),
    ({"decision": "maybe", "actor": "bilal"}, set(), True),             # malformed
    ({"decision": "approve", "actor": "  "}, set(), True),
    ("approve", set(), True),                                           # pre-four-eyes shape
])
def test_review_error(review, reviewed, refused):
    assert (review_error(review, reviewed) is not None) is refused
