"""The supervisor's review: the pause itself, what counts as a review, and the four-eyes rules."""
import logging

from langgraph.types import interrupt

from disputes.assess import summarize_evidence
from disputes.llm import FALLBACK_MODEL, FALLBACK_NEEDS_FOUR_EYES
from disputes.rules import cite
from disputes.state import DisputeState

log = logging.getLogger(__name__)


def supervisor_review(state: DisputeState) -> dict:
    """Pause the graph until a supervisor resumes it with {"decision": "approve" | "reject",
    "actor": <name>}. Runs once per review round."""
    # Blind: the payload never includes earlier reviews, so a second reviewer sees exactly
    # the screen the first one did
    payload = {
        "dispute_id": state["dispute_id"],
        "reason_code": state["reason_code"],
        "rationale": state["rationale"],
        "classify_model": state.get("classify_model"),
        "sources": cite(state["rules"]),
        "evidence": summarize_evidence(state["evidence"]),
        "case_file": state["case_file"],
    }
    reviewed = {r["actor"] for r in state.get("reviews", [])}
    while True:
        review = interrupt(payload)
        error = review_error(review, reviewed)
        if error is None:
            return {"reviews": [review]}
        # Ask again instead of raising. A raise leaves the bad resume value in the checkpoint
        # and LangGraph replays it on every later resume, so the dispute freezes. Each
        # interrupt() in this loop takes the next resume value, so a bad one is used once.
        # Same payload, unchanged: the next reviewer's screen (and its audit hash) must not
        # show that anything happened. The CLI reports the refusal; this logs it for any
        # caller that bypassed the CLI
        log.warning("%s: %s", state["dispute_id"], error)


def review_error(review, reviewed: set[str]) -> str | None:
    """Why a resume value can't be accepted as a review, or None. The CLI checks the same
    things first; this catches a caller that resumed without it."""
    if not isinstance(review, dict) or review.get("decision") not in ("approve", "reject") \
            or not str(review.get("actor", "")).strip():
        return "Review refused: it must be {'decision': 'approve' or 'reject', 'actor': <name>}"
    if review["actor"] in reviewed:
        return ("Review refused: that reviewer has already reviewed this dispute. "
                "The next review must be by a different person.")
    return None


FOUR_EYES_THRESHOLD = 500.0   # disputes of this amount or more need two reviews


def fallback_parts(classify_model: str | None, case_file: dict | None) -> list[str]:
    """Which parts of a dispute the fallback model wrote. Takes the two fields, not the
    state, so route_after_review (state) and show (interrupt payload) answer it the same way."""
    parts = []
    if classify_model == FALLBACK_MODEL:
        parts.append("classification")
    if (case_file or {}).get("model") == FALLBACK_MODEL:
        parts.append("case file")
    return parts


def second_review_reasons(state: DisputeState) -> list[str]:
    """Why one review isn't enough: any of "amount", "amount_unknown" and "fallback", or
    nothing. The rule route_after_review applies; a screen explaining it reads it from here."""
    # Evidence that failed to load has no transaction: amount None counts as high-value
    amount = (state.get("evidence", {}).get("transaction") or {}).get("amount")
    reasons = []
    if amount is None:
        reasons.append("amount_unknown")
    elif amount >= FOUR_EYES_THRESHOLD:
        reasons.append("amount")
    # Fallback output gets a second pair of eyes whatever the amount, while the fallback
    # sits in the middle band (see the bands in llm.py)
    if FALLBACK_NEEDS_FOUR_EYES and fallback_parts(state.get("classify_model"), state.get("case_file")):
        reasons.append("fallback")
    return reasons


def route_after_review(state: DisputeState) -> str:
    """High-value disputes, and any the fallback model wrote, need two reviews by different
    people, and both are collected before anything is decided: if a first reject closed the
    dispute, being asked second would tell the reviewer that the first one approved. Then
    approve + reject escalates, and otherwise the decision both made (or the only one) stands."""
    reviews = state["reviews"]
    if len(reviews) < 2 and second_review_reasons(state):
        return "supervisor_review"              # whatever the first decision was
    decisions = {r["decision"] for r in reviews}
    if decisions == {"approve", "reject"}:
        return "escalate"
    return "reject" if decisions == {"reject"} else "file_dispute"
