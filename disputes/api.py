"""HTTP front for the dispute graph: the portal submits, supervisors review.

    python bank/server.py                   # the mock bank MCP server, on port 8000
    DEMO_CLOCK=2026-11-01T00:00:00+00:00 uvicorn api:app --reload --port 8001
                                            # not 8000: that's the bank; docs at /docs

Identity is an API key per caller, mapped to a name and role in the API_KEYS environment
variable, e.g.
    API_KEYS='{"key-sub-123": {"name": "dispute-portal", "role": "submitter"},
               "key-ay-456": {"name": "ayesha", "role": "supervisor"}}'
Production would sign supervisors in through Entra ID instead; the API key stands in for
that identity, and the reviewer's name always comes from it, never from a request body.

Endpoints are plain def, not async def: FastAPI runs them (and the background task) in a
worker thread with no event loop, so evidence.run_async's asyncio.run path works unchanged.
"""

import hashlib
import hmac
import json
import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from langfuse import get_client
from pydantic import BaseModel, ConfigDict

from disputes.graph import build_graph
from disputes.review import fallback_parts
from disputes.service import resume_and_record, run_config, submit_dispute
from disputes.storage import open_storage

log = logging.getLogger(__name__)

ROLES = {"submitter", "supervisor"}


def load_keys(raw: str) -> dict[str, dict]:
    """Parse API_KEYS, failing at startup on a malformed entry rather than at the first
    request that happens to use it."""
    keys = json.loads(raw)
    for key, who in keys.items():
        if not isinstance(who, dict) or not str(who.get("name", "")).strip() or who.get("role") not in ROLES:
            raise ValueError(f"API_KEYS entry for {key[:4]}… needs a name and a role in {sorted(ROLES)}")
    return keys


KEYS = load_keys(os.environ["API_KEYS"])


def load_clock(raw: str | None) -> str | None:
    """The time every dispute is stamped as received, or None for the real time. The mock bank's
    data is frozen at 2026-11-01 and merchant stats count the 30 days before received_at, so
    wherever that bank is used DEMO_CLOCK has to say so; with a real bank, leave it unset.
    Checked at startup: a bad value would otherwise show up as a merchant with no disputes."""
    if not raw:
        return None
    if datetime.fromisoformat(raw).tzinfo is None:
        raise ValueError(f"DEMO_CLOCK needs a timezone, e.g. {raw}+00:00")
    return raw


DEMO_CLOCK = load_clock(os.environ.get("DEMO_CLOCK"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """One compiled graph and one checkpointer connection for the life of the server:
    Postgres with DATABASE_URL, SQLite without (storage.open_storage)."""
    with open_storage() as checkpointer:
        app.state.graph = build_graph().compile(checkpointer=checkpointer)
        try:
            yield
        finally:
            get_client().shutdown()   # flush traces, as the CLI does


app = FastAPI(title="Dispute Agent", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Identity and roles
# ---------------------------------------------------------------------------

def key_id(key: str) -> str:
    """Fingerprint of an API key, for the audit log: says which credential acted (a name can
    be shared or reused), traceable by hashing each issued key, and never the key itself."""
    return "key:" + hashlib.sha256(key.encode()).hexdigest()[:8]


def caller(x_api_key: str | None = Header(default=None)) -> dict:
    """The caller's {"name", "role", "key_id"}. A missing key is 401 like a wrong one
    (Header(...) would make it a 422 validation error, which tells the client the wrong thing)."""
    if x_api_key:
        # compare_digest against every key: the time taken doesn't hint at how close a guess was
        for key, who in KEYS.items():
            if hmac.compare_digest(x_api_key.encode(), key.encode()):
                return {**who, "key_id": key_id(key)}
    raise HTTPException(401, "Missing or unknown API key")


def require(role: str):
    def check(c: dict = Depends(caller)) -> dict:
        if c["role"] != role:
            raise HTTPException(403, f"Requires role {role!r}")
        return c
    return check


def any_caller(c: dict = Depends(caller)) -> dict:
    return c


def graph(request: Request):
    return request.app.state.graph


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

# Accepted but not yet checkpointed: lets a poll right after the 202 say "processing"
# instead of 404. In memory, so a restart forgets it; by then the dispute either reached
# its first checkpoint or its background task died with the process.
_accepted: set[str] = set()

# One review at a time per dispute: two supervisors resuming the same thread at once
# would both pass the checks before either resume landed
_review_locks: dict[str, threading.Lock] = {}
_review_locks_guard = threading.Lock()


def review_lock(dispute_id: str) -> threading.Lock:
    with _review_locks_guard:
        return _review_locks.setdefault(dispute_id, threading.Lock())


def dispute_status(snapshot) -> str:
    """filed / rejected / escalated / needs_manual_triage once terminal; otherwise
    awaiting_review, failed (a node raised: LangGraph keeps the error in the checkpoint),
    or processing. Deliberately says nothing about earlier reviews: a second reviewer who
    polls this must not learn the first one's decision."""
    if snapshot.values.get("status"):
        return snapshot.values["status"]
    # Before the next check: if supervisor_review itself raised, next still points at it,
    # but there is no interrupt to review
    if any(t.error for t in snapshot.tasks):
        return "failed"
    if snapshot.next == ("supervisor_review",) and snapshot.tasks[0].interrupts:
        return "awaiting_review"
    return "processing"


def load(g, dispute_id: str):
    snapshot = g.get_state({"configurable": {"thread_id": dispute_id}})
    if not snapshot.values:
        if dispute_id in _accepted:
            return None
        raise HTTPException(404, f"No dispute {dispute_id}")
    return snapshot


def awaiting_review(g, dispute_id: str):
    snapshot = load(g, dispute_id)
    status = "processing" if snapshot is None else dispute_status(snapshot)
    if status != "awaiting_review":
        raise HTTPException(409, f"{dispute_id} is not awaiting review (status: {status})")
    return snapshot


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

class NewDispute(BaseModel):
    complaint: str
    transaction_id: str


class Review(BaseModel):
    # extra="forbid": a body that tries to name the reviewer is refused (422), not silently
    # ignored, so a client that thinks it can set the actor finds out at once
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]
    # no "actor" field: identity comes from the API key, never the body


@app.get("/", include_in_schema=False)
def home():
    """The public demo page. It calls only /demo (demo.py)."""
    return FileResponse(Path(__file__).with_name("static") / "demo.html")   # wherever uvicorn was started


@app.get("/health")
def health():
    return {"ok": True}


def run_dispute(g, dispute_id: str, complaint: str, transaction_id: str):
    """Background task: the full graph run, up to the supervisor_review pause."""
    try:
        # Without DEMO_CLOCK, intake stamps the real time
        clock = {"received_at": DEMO_CLOCK} if DEMO_CLOCK else {}
        submit_dispute(g, complaint, transaction_id, run_config(dispute_id, "dispute-api"),
                       dispute_id=dispute_id, **clock)
    except Exception:
        # The checkpoint holds the error (status shows "failed"); the cause goes to the log,
        # not to the submitter
        log.exception("dispute %s failed", dispute_id)
    finally:
        _accepted.discard(dispute_id)


def start_dispute(g, bg: BackgroundTasks, complaint: str, transaction_id: str, prefix: str = "") -> str:
    """Queue one dispute and return its ID. The prefix marks where it came from: the public
    demo's start with "demo-" (demo.py), and a real one is a bare UUID, so never does."""
    dispute_id = f"{prefix}{uuid.uuid4()}"
    _accepted.add(dispute_id)
    bg.add_task(run_dispute, g, dispute_id, complaint, transaction_id)
    return dispute_id


@app.post("/disputes", status_code=202)
def create(body: NewDispute, bg: BackgroundTasks, g=Depends(graph), c=Depends(require("submitter"))):
    # Checked here, not only in submit_dispute, so an empty complaint is a 422 the portal
    # sees, not a background failure it has to poll to find
    if not body.complaint.strip():
        raise HTTPException(422, "Empty complaint: nothing to classify")
    dispute_id = start_dispute(g, bg, body.complaint, body.transaction_id)
    return JSONResponse({"dispute_id": dispute_id, "status": "processing"}, status_code=202,
                        headers={"Location": f"/disputes/{dispute_id}"})


@app.get("/disputes/{dispute_id}")
def get_dispute(dispute_id: str, g=Depends(graph), c=Depends(any_caller)):
    snapshot = load(g, dispute_id)
    return {"dispute_id": dispute_id,
            "status": "processing" if snapshot is None else dispute_status(snapshot)}


def review_screen(snapshot) -> dict:
    """What the supervisor decides on: the interrupt payload, exactly as `disputes.cli show`
    renders it. Blind: built from the payload only, so both reviewers see the same screen."""
    payload = snapshot.tasks[0].interrupts[0].value
    return {**payload,
            "fallback_parts": fallback_parts(payload.get("classify_model"), payload.get("case_file"))}


@app.get("/disputes/{dispute_id}/review")
def get_review(dispute_id: str, g=Depends(graph), c=Depends(require("supervisor"))):
    return review_screen(awaiting_review(g, dispute_id))


@app.post("/disputes/{dispute_id}/review")
def post_review(dispute_id: str, body: Review, g=Depends(graph), c=Depends(require("supervisor"))):
    actor = c["name"]
    with review_lock(dispute_id):
        snapshot = awaiting_review(g, dispute_id)
        # 403, not 409: the dispute is in the right state, this caller may not do this to it
        if actor in {r["actor"] for r in snapshot.values.get("reviews", [])}:
            raise HTTPException(403, f"{actor} has already reviewed {dispute_id}. "
                                     "The next review must be by a different person.")
        config = run_config(dispute_id, "dispute-review")
        outcome = resume_and_record(g, config, dispute_id, body.decision, actor, snapshot,
                                    key_id=c["key_id"])
        if "refused" in outcome:
            raise HTTPException(409, f"{outcome['refused']} (audit row {outcome['voided_row']} voided)")
        return {"dispute_id": dispute_id, "status": dispute_status(g.get_state(config))}


# Last, not at the top: demo.py calls the functions above, so they have to exist first
from disputes.demo import router as demo_router  # noqa: E402

app.include_router(demo_router)
