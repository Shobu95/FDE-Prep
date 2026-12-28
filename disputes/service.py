"""What a caller does to a dispute: submit it, and resume it with a recorded review.
Shared by every front (cli.py, api.py, demo.py), so no caller has its own way in."""
from dotenv import load_dotenv
from langfuse.langchain import CallbackHandler
from langgraph.types import Command

load_dotenv()   # first: audit.py reads DATABASE_URL and AUDIT_DB when it's imported

from disputes.audit import AUDIT_DB, record  # noqa: E402
from disputes.redact import redact  # noqa: E402
from disputes.review import review_error  # noqa: E402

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
