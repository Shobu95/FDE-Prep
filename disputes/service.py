"""What a caller does to a dispute: submit it, and resume it with a recorded review.
Shared by every front (cli.py, api.py, demo.py), so no caller has its own way in. The second
half is the HTTP side, which only api.py and demo.py use."""
import logging
import threading
import uuid

from dotenv import load_dotenv
from fastapi import BackgroundTasks, HTTPException, Request
from langfuse.langchain import CallbackHandler
from langgraph.types import Command

load_dotenv()   # first: audit.py reads DATABASE_URL and AUDIT_DB when it's imported

from disputes.audit import AUDIT_DB, record  # noqa: E402
from disputes.redact import redact  # noqa: E402
from disputes.review import fallback_parts, review_error  # noqa: E402

log = logging.getLogger(__name__)

langfuse_handler = CallbackHandler()


def run_config(dispute_id: str, name: str) -> dict:
    return {
        "configurable": {"thread_id": dispute_id},
        "callbacks": [langfuse_handler],
        "run_name": name,
        "metadata": {
            "langfuse_session_id": dispute_id,
            "langfuse_tags": ["dispute-agent"],
        },
    }


def thread_config(dispute_id: str) -> dict:
    """Each dispute is its own checkpoint thread, keyed by dispute_id."""
    return run_config(dispute_id, "dispute-inspect")


def submit_dispute(graph, complaint: str, transaction_id: str | None, config: dict, **extra) -> dict:
    """The single way a new complaint enters the graph: redacted before the first checkpoint,
    trace or prompt sees it. (review resumes with Command and carries no complaint text.)
    An empty or whitespace-only complaint is refused here, before invoke: there's nothing to
    classify, so nothing should be checkpointed, traced or sent to a model."""
    if not complaint or not complaint.strip():
        raise ValueError("Empty complaint: nothing to classify, so nothing was stored or sent")
    return graph.invoke(
        {"raw_complaint": redact(complaint), "transaction_id": transaction_id, **extra},
        config,
    )


def resume_and_record(graph, config, dispute_id, decision, actor, state, key_id=None) -> dict:
    """Record the review, resume the graph with it, and void the record if the node refused
    it (possible when the state changed after the checks above, e.g. two reviews at once).
    Returns {"state": <values after resuming>} or {"refused": <reason>, "voided_row": <id>};
    the caller (CLI or API) decides how to report it. key_id: the API key's fingerprint,
    recorded beside the name (None from the CLI, which has no key)."""
    # Recorded before resuming: if the resume fails, the log still shows the decision that
    # was made and what it was made on. The payload is the interrupt's, i.e. what review showed
    row = record(AUDIT_DB, dispute_id, actor, decision, state.tasks[0].interrupts[0].value, key_id)
    before = len(state.values.get("reviews", []))
    result = graph.invoke(Command(resume={"decision": decision, "actor": actor}), config)

    after = graph.get_state(config)
    if after.next == ("supervisor_review",) and len(after.values.get("reviews", [])) == before:
        # The node asked again instead of accepting: append-only, so void with a new row
        # The screen doesn't carry the reason (it stays blind), so work it out the node's way
        reviewed = {r["actor"] for r in after.values.get("reviews", [])}
        error = review_error({"decision": decision, "actor": actor}, reviewed) \
            or "Review refused by supervisor_review"
        record(AUDIT_DB, dispute_id, actor, "void", {"voids": row, "reason": error}, key_id)
        return {"refused": error, "voided_row": row}
    return {"state": result}


# ---------------------------------------------------------------------------
# Over HTTP: what api.py (callers with a key) and demo.py (visitors) both do
# ---------------------------------------------------------------------------

# When every dispute is stamped as received, or None for the real time. api.py sets it at
# startup, checked (load_clock)
DEMO_CLOCK: str | None = None


def graph(request: Request):
    return request.app.state.graph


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


def review_screen(snapshot) -> dict:
    """What the supervisor decides on: the interrupt payload, exactly as `disputes.cli show`
    renders it. Blind: built from the payload only, so both reviewers see the same screen."""
    payload = snapshot.tasks[0].interrupts[0].value
    return {**payload,
            "fallback_parts": fallback_parts(payload.get("classify_model"), payload.get("case_file"))}


def review_dispute(g, dispute_id: str, decision: str, actor: str, key_id: str | None) -> dict:
    """One accepted review over HTTP, or the 403/409 that refuses it. The caller says who acted:
    api.py from the API key, demo.py from the character the visitor plays."""
    with review_lock(dispute_id):
        snapshot = awaiting_review(g, dispute_id)
        # 403, not 409: the dispute is in the right state, this caller may not do this to it
        if actor in {r["actor"] for r in snapshot.values.get("reviews", [])}:
            raise HTTPException(403, f"{actor} has already reviewed {dispute_id}. "
                                     "The next review must be by a different person.")
        config = run_config(dispute_id, "dispute-review")
        outcome = resume_and_record(g, config, dispute_id, decision, actor, snapshot,
                                    key_id=key_id)
        if "refused" in outcome:
            raise HTTPException(409, f"{outcome['refused']} (audit row {outcome['voided_row']} voided)")
        return {"dispute_id": dispute_id, "status": dispute_status(g.get_state(config))}
