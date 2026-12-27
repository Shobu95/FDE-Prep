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
import threading
import time
from collections import deque
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel

import api   # api.py imports this module on its last lines, once everything used here exists

router = APIRouter(prefix="/demo")

PREFIX = "demo-"

# All but the first are eval cases (evals/cases.jsonl), so the demo shows behaviour that is
# measured. Copied, not read: evals/ isn't in the image. test_demo.py fails
# if they drift apart
SCENARIOS = {
    "failing-merchant": {"title": "The shop that stopped shipping",
                         "transaction_id": "txn-high-1",   # $1,200: needs two approvals
                         "complaint": "I paid for an order and it never arrived."},
    "fake-online": {"title": "The online charge made in person",
                    "transaction_id": "txn-fake-1",
                    "complaint": "Someone made an online purchase with my card that I never authorized."},
    "refunded": {"title": "The refund that already happened",
                 "transaction_id": "txn-refund-1",
                 "complaint": "The order I placed online with Corner Bistro arrived broken."},
    "duplicate": {"title": "One dinner, charged twice",
                  "transaction_id": "txn-dup-1",
                  "complaint": "Corner Bistro charged me twice for the same dinner, "
                               "two identical charges a minute apart."},
    "ce3": {"title": "The stranger who was a regular",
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
    # The address that connected. Behind a proxy that is the proxy, and every visitor shares
    # one hourly limit: too strict, never too loose. X-Forwarded-For isn't read here because
    # a visitor can send their own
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
    the real one: after the first approval both look exactly as they did before it."""
    snapshot = api.load(g, dispute_id)
    status = "processing" if snapshot is None else api.dispute_status(snapshot)
    return {"dispute_id": dispute_id, "status": status,
            "review": api.review_screen(snapshot) if status == "awaiting_review" else None}


@router.post("/disputes/{dispute_id}/review")
def review(body: DemoReview, dispute_id: str = Depends(demo_only), g=Depends(api.graph)):
    # post_review checks this too, but it makes the dispute's lock first and keeps it. With no
    # API key in front, made-up IDs would each leave a lock in memory
    api.awaiting_review(g, dispute_id)
    return api.post_review(dispute_id, api.Review(decision=body.decision), g,
                           {"name": f"demo:{body.reviewer}", "key_id": None})
