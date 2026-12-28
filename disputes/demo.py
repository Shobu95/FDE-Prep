"""The public demo: anyone can start a prepared dispute and review it, no API key.

It runs the real agent (api.py's own submit and review functions), so what keeps it safe is
what a visitor can't do:
    - choose the complaint or the transaction: they pick a scenario, nothing else
    - reach a real dispute: every demo ID starts with "demo-", real ones never do, and
      demo_only turns anything else away before a dispute is looked up
    - spend without limit: PER_VISITOR_PER_HOUR and PER_DAY
Reviewers here are characters the visitor plays, not identities, so the audit log names them
"demo:reviewer-1" with no key_id: they can't be mistaken for a supervisor with a key.
"""
import os
import threading
import time
from collections import deque
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel

from disputes import api   # api.py imports this module on its last lines, once everything used here exists
from disputes.assess import deciding_line
from disputes.review import FOUR_EYES_THRESHOLD, second_review_reasons

router = APIRouter(prefix="/demo")

PREFIX = "demo-"

# All but the first are eval cases (evals/cases.jsonl), so the demo shows behaviour that is
# measured. Copied, not read: evals/ isn't in the image. test_demo.py fails
# if they drift apart. Titles say what the cardholder claims, never what the agent finds:
# that would give away the ending
SCENARIOS = {
    "failing-merchant": {"title": "The order that never arrived",
                         "transaction_id": "txn-high-1",   # $1,200: needs two reviews
                         "complaint": "I paid for an order and it never arrived."},
    "fake-online": {"title": "The purchase I never made",
                    "transaction_id": "txn-fake-1",
                    "complaint": "Someone made an online purchase with my card that I never authorized."},
    "refunded": {"title": "The order that arrived broken",
                 "transaction_id": "txn-refund-1",
                 "complaint": "The order I placed online with Corner Bistro arrived broken."},
    "duplicate": {"title": "One dinner, charged twice",
                  "transaction_id": "txn-dup-1",
                  "complaint": "Corner Bistro charged me twice for the same dinner, "
                               "two identical charges a minute apart."},
    "ce3": {"title": "The charge I don't recognise",
            "transaction_id": "txn-ce3-1",
            "complaint": "There's an online charge from Corner Bistro on my card that I didn't make."},
}
PER_VISITOR_PER_HOUR = 5
PER_DAY = 100
HOUR, DAY = 3600, 24 * 3600


class Start(BaseModel):
    scenario: str


class DemoReview(BaseModel):
    reviewer: Literal["reviewer-1", "reviewer-2"]
    decision: Literal["approve", "reject"]


def demo_only(dispute_id: str) -> str:
    """Path dependency on every /demo/disputes/{id} route. Same 404 as an ID that doesn't
    exist, so it doesn't confirm that a real one does."""
    if not dispute_id.startswith(PREFIX):
        raise HTTPException(404, f"No dispute {dispute_id}")
    return dispute_id


# ---------------------------------------------------------------------------
# Limits. In memory: right for one copy of the app, and a restart resets them
# ---------------------------------------------------------------------------

# (when, visitor) for each start in the last 24 hours, oldest first. Only accepted starts are
# added, so it never holds more than PER_DAY entries, however many visitors knock
_starts: deque[tuple[float, str]] = deque()
_starts_guard = threading.Lock()   # endpoints run in worker threads: check and add together


def visitor(request: Request) -> str:
    """The address the hourly limit counts by. In Azure the app only ever sees the ingress
    connect, which appends the visitor's address to X-Forwarded-For. Only the rightmost entry
    is Azure's; the rest is whatever the visitor sent, and trusting it would hand out a fresh
    limit per made-up address. Put another proxy in front (Front Door) and this must change.

    CONTAINER_APP_NAME is set by Azure Container Apps itself. Anywhere else nothing vouches
    for the header, so it's ignored and the connecting address counts."""
    if os.environ.get("CONTAINER_APP_NAME"):
        forwarded = request.headers.getlist("x-forwarded-for")
        if forwarded and (address := forwarded[-1].rsplit(",", 1)[-1].strip()):
            return address
    return request.client.host if request.client else "unknown"


def take_slot(who: str) -> None:
    """Count one start against both limits, or 429 and count nothing."""
    now = time.monotonic()
    with _starts_guard:
        while _starts and _starts[0][0] <= now - DAY:
            _starts.popleft()
        if len(_starts) >= PER_DAY:
            raise HTTPException(429, "The demo has reached its limit for today. Try again tomorrow.")
        if sum(v == who and at > now - HOUR for at, v in _starts) >= PER_VISITOR_PER_HOUR:
            raise HTTPException(429, f"Limit reached: {PER_VISITOR_PER_HOUR} demo disputes an hour. "
                                     "Try again later.")
        _starts.append((now, who))


# ---------------------------------------------------------------------------
# What a visitor may see
# ---------------------------------------------------------------------------

def public_screen(screen: dict) -> dict:
    """The review screen, plus which evidence line decided it (deciding_evidence, for the page to
    highlight), minus the reason the bank couldn't be read. That is a raw error (it
    can hold internal URLs) and it's for the supervisor, whose screen and audit row keep it.
    Every field written after the error is replaced, the model's included: the error was in
    its prompt, so it may have repeated it anywhere."""
    case = screen["case_file"]
    if case["verdict"] != "evidence_unavailable":
        return {**screen, "deciding_evidence": deciding_line(case, screen["evidence"])}
    finding = "The bank's records couldn't be read, so the claim wasn't checked against them"
    return {**screen,
            "evidence": ["Bank records: unavailable"],
            "deciding_evidence": None,
            "case_file": {
                "verdict": case["verdict"],
                "recommendation": case["recommendation"],
                "model": case["model"],
                "checks": [{"check": "evidence", "result": "unavailable", "detail": finding}],
                "summary": f"Recommendation: {case['recommendation']}. Decisive finding: {finding}",
                "model_summary": "", "requirements": [], "gaps": []}}


def two_reviews(state: dict) -> str | None:
    """Why this dispute needs two people, in the visitor's words, or None if one is enough.
    From the state's facts, not its reviews, so it reads the same before and after the first."""
    reasons = second_review_reasons(state)
    if not reasons:
        return None
    limit = f"${FOUR_EYES_THRESHOLD:,.0f}"
    amount = (state["evidence"].get("transaction") or {}).get("amount") or 0
    return " ".join({
        "amount": f"Disputes of {limit} or more need two people to review them. This one is for ${amount:,.2f}.",
        "amount_unknown": f"Disputes of {limit} or more need two people to review them. This one's amount "
                          "couldn't be read, so the same rule applies.",
        "fallback": "A backup model wrote part of this case, so two people have to review it.",
    }[r] for r in reasons)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/scenarios")
def scenarios():
    return [{"name": name, "title": s["title"], "complaint": s["complaint"]}
            for name, s in SCENARIOS.items()]


@router.post("/disputes", status_code=202)
def start(body: Start, request: Request, bg: BackgroundTasks, g=Depends(api.graph)):
    scenario = SCENARIOS.get(body.scenario)
    if scenario is None:                       # before take_slot: a typo doesn't cost a start
        raise HTTPException(404, f"No scenario {body.scenario!r}")
    take_slot(visitor(request))
    dispute_id = api.start_dispute(g, bg, scenario["complaint"], scenario["transaction_id"], prefix=PREFIX)
    return {"dispute_id": dispute_id, "status": "processing"}


@router.get("/disputes/{dispute_id}")
def get(dispute_id: str = Depends(demo_only), g=Depends(api.graph)):
    """The status, and the review screen with it while the dispute awaits review. As blind as
    the real one: after the first review both look exactly as they did before it."""
    snapshot = api.load(g, dispute_id)
    status = "processing" if snapshot is None else api.dispute_status(snapshot)
    return {"dispute_id": dispute_id, "status": status,
            # The node that runs next: while processing, the one running now. The page's progress
            # row shows this. None before the first checkpoint and once the dispute is closed
            "step": snapshot.next[0] if snapshot and snapshot.next else None,
            "two_reviews": two_reviews(snapshot.values) if status == "awaiting_review" else None,
            "review": public_screen(api.review_screen(snapshot)) if status == "awaiting_review" else None}


@router.post("/disputes/{dispute_id}/review")
def review(body: DemoReview, dispute_id: str = Depends(demo_only), g=Depends(api.graph)):
    # post_review checks this too, but it makes the dispute's lock first and keeps it. With no
    # API key in front, made-up IDs would each leave a lock in memory
    api.awaiting_review(g, dispute_id)
    return api.post_review(dispute_id, api.Review(decision=body.decision), g,
                           {"name": f"demo:{body.reviewer}", "key_id": None})
