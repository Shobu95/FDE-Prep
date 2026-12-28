"""Chargeback dispute pipeline.

Flow: intake -> classify -> (retrieve_rules -> gather_evidence -> assess
      -> supervisor_review -> file_dispute | reject) | manual_review

CLI:
    python main.py run                             # run every test complaint through the graph
    python main.py inspect <dispute_id>            # show a dispute's current state and history
    python main.py review <dispute_id> <decision>  # approve/reject a dispute paused for review
    python main.py show <dispute_id>               # show what the supervisor sees for a paused dispute
    python main.py try <transaction_id> "<complaint>"  # run one dispute against a mock-bank transaction
"""

import asyncio
import concurrent.futures
import contextvars
import json
import logging
import operator
import os
import sys
import threading
import textwrap
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from disputes.rules import cite, get_rules
from disputes.assess import assess, summarize_evidence
from disputes.redact import redact, contains_card
from disputes import audit
from disputes.audit import AUDIT_DB, record
from disputes.llm import FALLBACK_MODEL, FALLBACK_NEEDS_FOUR_EYES, invoke_with_fallback
from langfuse import get_client
from langfuse.langchain import CallbackHandler

load_dotenv()

# SQLite file for checkpoints when DATABASE_URL isn't set (see open_storage)
CHECKPOINT_DB = os.environ.get("CHECKPOINT_DB", "checkpoints.db")


@contextmanager
def open_storage():
    """The checkpointer, and the audit table ready beside it. Postgres when DATABASE_URL is
    set (the compose stack), SQLite otherwise (the CLI and the tests: no database server).
    The Postgres packages are imported only on that path, so CI doesn't need them.
    Creating tables is opt-in (DB_SETUP_ON_START, set only by the local compose stack): in
    Azure the agent connects as disputes_app, which owns nothing and so can't remove the audit
    triggers. There, scripts/setup_db.py creates everything, run by a person as the owner.
    CHECKPOINT_DB is read here, at call time, so tests can point it elsewhere."""
    url = os.environ.get("DATABASE_URL")
    if url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool   # PostgresSaver depends on it
        # A pool that tests each connection before handing it out, not from_conn_string's
        # single connection: once that drops (database restarted, idle too long), every
        # request fails until the agent restarts. The kwargs are the ones PostgresSaver needs
        with ConnectionPool(url, min_size=1, max_size=4, open=True,
                            check=ConnectionPool.check_connection,
                            kwargs={"autocommit": True, "prepare_threshold": 0,
                                    "row_factory": dict_row}) as pool:
            pool.wait(timeout=30)     # a bad URL or password stops startup, not the first request
            checkpointer = PostgresSaver(pool)
            if os.environ.get("DB_SETUP_ON_START"):
                checkpointer.setup()  # creates or migrates its tables; safe to run every start
                audit.setup(url)
            yield checkpointer
    else:
        with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
            yield checkpointer        # the SQLite audit table is created on its first write
log = logging.getLogger(__name__)

langfuse_handler = CallbackHandler()


# ---------------------------------------------------------------------------
# State: the dict that flows through every node
# ---------------------------------------------------------------------------

class DisputeState(TypedDict):
    # Set by the caller
    raw_complaint: str
    dispute_id: str
    # Set by intake
    received_at: str
    # Set by classify
    reason_code: str
    confidence: float
    rationale: str
    classify_model: str      # which LLM classified: the primary, or the fallback
    # Set by supervisor_review: one entry per review, {"decision": ..., "actor": ...}.
    # operator.add appends each node's return instead of overwriting the key
    reviews: Annotated[list[dict], operator.add]
    # Set by the terminal node (file_dispute / reject / manual_review)
    status: str
    rules: list[dict]
    transaction_id: str
    evidence: dict
    # Set by assess
    case_file: dict


# ---------------------------------------------------------------------------
# Classifier: reason codes, output schema, and the LLM
# ---------------------------------------------------------------------------

# The Visa reason codes the LLM chooses from
REASON_CODES = """
10.4 - Fraud, card-absent: the cardholder did not make or authorize the transaction and does not know who did. Purchases by family members or anyone the cardholder gave access to the card are not 10.4. the transaction happened online, by phone, or by mail, and that fraudulent use of the card in person at a store is not 10.4
12.6 - Duplicate processing: the cardholder was charged more than once for the same single purchase. also covers being charged on the card for a purchase already paid by other means (cash, another card)
13.1 - Merchandise/services not received: the cardholder paid for a one-off purchase that the merchant never delivered or provided. Does not cover cancelled subscriptions or recurring charges. if the cardholder cancelled, it isn't 13.1 (that's 13.7)
13.3 - Not as described or defective: the merchandise arrived, but was damaged, defective, or materially different from what was ordered. counterfeit goods are excluded (Visa handles them separately, as 13.4), also covers services that were poorly performed, or caused damage
OTHER - Does not clearly fit any code above, or it is unclear whether this is a valid dispute at all.
"""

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


# The structured output the LLM must return
class Classification(BaseModel):
    rationale: str = Field(description="One sentence explaining the choice")

    reason_code: Literal["10.4", "12.6", "13.1", "13.3", "OTHER"] = Field(
        description="The Visa reason code that best fits the complaint"
    )

    # Bounds, not just a description: they go into the schema the model sees, and an answer
    # on another scale (the OpenRouter fallback said 95.0) fails validation instead of passing
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence from 0.0 to 1.0")




def build_classify_prompt(complaint: str) -> str:
    """Wrap the cardholder's complaint in the analyst instructions."""
    return f"""\
    You are a chargeback analyst at a card-issuing bank, reviewing disputes filed by cardholders.

    Your task: classify the cardholder's complaint into the correct Visa reason code, with a confidence score and a one-sentence rationale.

    Reason codes:
    {REASON_CODES}

    Rules:
    - Classify by the main thing the cardholder is disputing, not every detail they mention.
    - If the merchandise or service was received, it is not 13.1.
    - If the complaint doesn't clearly fit a code above, or it's unclear whether this is a valid dispute at all, choose OTHER. Never force a complaint into the closest match.

    <complaint>
    {complaint}
    </complaint>"""


# ---------------------------------------------------------------------------
# Nodes and routers, in the order a dispute moves through them.
# Each node receives the full state and returns only the keys it changes.
# ---------------------------------------------------------------------------

def intake(state: DisputeState) -> dict:
    """Stamp the dispute with the time it was received. The clock is injectable: if the
    caller already set received_at (tests pass the seeded bank's 2026-11-01), keep it."""
    # Alarm, not a fix: complaints are redacted in submit_dispute. Redacting here instead
    # would hide whichever caller bypassed it
    if contains_card(state["raw_complaint"]):
        raise ValueError("Unredacted card number reached intake: a caller bypassed submit_dispute")
    if state.get("received_at"):
        return {}
    return {"received_at": datetime.now(timezone.utc).isoformat()}


def classify(state: DisputeState) -> dict:
    """Ask the LLM for a reason code, confidence, and rationale."""
    classification, model = invoke_with_fallback(Classification, build_classify_prompt(state["raw_complaint"]))
    return {
        "classify_model": model,
        "reason_code": classification.reason_code,
        "confidence": classification.confidence,
        "rationale": classification.rationale,
    }

def retrieve_rules(state: DisputeState) -> dict:
    """Look up the Visa rule chunks that apply to the classified reason code."""
    return {"rules": get_rules(state["reason_code"])}


# The mock bank, a long-running MCP server over streamable HTTP: start it first with
# `python bank/server.py` (127.0.0.1:8000/mcp). Over stdio every dispute spawned a fresh
# server process; now each gather is just HTTP calls to one that's already up.
BANK_URL = os.environ.get("BANK_URL", "http://127.0.0.1:8000/mcp")

# The bank wants an Entra ID app token on every request. Credentials are built on first use,
# not at import: the tests and CI import this module without Entra credentials.
_msal = None
_msal_lock = threading.Lock()
_managed_identity = None


def bank_token() -> str:
    """A current token for the bank. Asked for per MCP session, not once at startup: tokens
    expire after about an hour and this process runs for days. Both credentials cache the
    token and only go back to Entra when it's close to expiring, so asking costs nothing.

    The credential is chosen explicitly, never by DefaultAzureCredential: that tries a chain
    of sources and quietly uses the first that works, your own `az login` included, so the
    agent could reach the bank as you on your laptop and fail only once it's deployed."""
    scope = os.environ["BANK_AUDIENCE"] + "/.default"
    if os.environ.get("USE_MANAGED_IDENTITY"):
        return _managed_identity_token(scope)  # Azure: the platform holds the identity, no secret
    # Local Compose: the dispute-agent registration's client secret, from .env
    global _msal
    with _msal_lock:
        if _msal is None:
            import msal
            _msal = msal.ConfidentialClientApplication(
                os.environ["AGENT_CLIENT_ID"],
                authority=f"https://login.microsoftonline.com/{os.environ['AZURE_TENANT_ID']}",
                client_credential=os.environ["AGENT_CLIENT_SECRET"],
            )
    result = _msal.acquire_token_for_client(scopes=[scope])
    if "access_token" not in result:
        # The error code only: the description can echo request details into logs and traces
        raise RuntimeError(f"bank token: {result.get('error')}")
    return result["access_token"]


def _managed_identity_token(scope: str) -> str:
    # One credential for the process: its token cache lives on the instance, so a new one per
    # call would go back to the identity endpoint on every dispute.
    global _managed_identity
    with _msal_lock:
        if _managed_identity is None:
            from azure.identity import ManagedIdentityCredential
            # User-assigned (id-dispute-agent), so Azure has to be told which one. It exists
            # apart from the container app, so its access was granted before the first deploy
            _managed_identity = ManagedIdentityCredential(
                client_id=os.environ["AGENT_IDENTITY_CLIENT_ID"])
    try:
        return _managed_identity.get_token(scope).token
    except Exception as e:
        # The class only, as with MSAL's code: azure-identity's messages carry AADSTS text and
        # trace IDs. `from None` keeps them out of the traceback gather_evidence logs.
        raise RuntimeError(f"bank token: managed identity: {type(e).__name__}") from None


def _parse(result) -> dict:
    """MCP tools return a list of content blocks; ours hold one text block of JSON."""
    return json.loads(result[0]["text"])


def run_async(coro):
    """Run a coroutine from sync code, whether or not an event loop is already running.
    Callers like Langfuse's run_experiment (or a notebook, or an async server) run this
    graph inside a loop, where asyncio.run() refuses to start a second one; then the
    coroutine gets its own loop on a worker thread."""
    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False
    # Outside the except block: asyncio.run inside it would chain "no running event loop"
    # onto every error the coroutine raises, burying the real one in tracebacks
    if not in_loop:
        return asyncio.run(coro)                      # no loop: the normal CLI path
    ctx = contextvars.copy_context()                  # carry context (tracing state) into the worker thread
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


async def _gather(transaction_id: str, as_of: str, config: RunnableConfig) -> dict:
    """config is the node's run config: passing it to every tool call puts the calls
    in the dispute's trace (Langfuse callback) instead of leaving them untraced."""
    # A new client per session, so each one carries a current token
    client = MultiServerMCPClient({"bank": {
        # Spelled streamable_http here and streamable-http in the server: the adapter accepts both
        "transport": "streamable_http",
        "url": BANK_URL,
        "headers": {"Authorization": f"Bearer {bank_token()}"},
    }})
    async with client.session("bank") as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}

        async def call(name: str, **args) -> dict:
            return _parse(await tools[name].ainvoke(args, config=config))

        txn = await tools["get_transaction"].ainvoke({"transaction_id": transaction_id}, config=config)
        print(type(txn), txn)   # raw shape from the adapter, before parsing
        txn = _parse(txn)
        if "error" in txn:
            return {"error": txn["error"]}

        return {
            "transaction": txn,
            "history": await call("get_card_merchant_history", transaction_id=transaction_id),
            "prior_disputes": await call("get_prior_disputes", card_id=txn["card_id"]),
            "merchant_stats": await call("get_merchant_dispute_stats",
                                         transaction_id=transaction_id, as_of=as_of),
        }


def gather_evidence(state: DisputeState, config: RunnableConfig) -> dict:
    """Pull the transaction and its card/merchant context from the bank.
    as_of is received_at: merchant stats are counted up to when the dispute came in."""
    if not state.get("transaction_id"):
        return {"evidence": {"error": "no transaction_id on the dispute"}}
    try:
        evidence = run_async(_gather(state["transaction_id"], state["received_at"], config))
    except Exception as e:
        # No token, bank down, bank refused us: the evidence is missing, which is not the same
        # as the bank having nothing to say. Recorded as an error, so the checks say
        # "unavailable" and the supervisor sees why, instead of the dispute just failing
        cause = _root_cause(e)
        log.exception("%s: evidence unavailable", state.get("dispute_id"))
        return {"evidence": {"error": f"bank unavailable: {type(cause).__name__}: {str(cause)[:200]}"}}
    return {"evidence": evidence}


def _root_cause(e: BaseException) -> BaseException:
    """MCP's client runs in task groups, so a bank 401 arrives wrapped in ExceptionGroups:
    unwrap to the first real error, which is the one worth showing."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return e


def route_after_classify(state: DisputeState) -> str:
    """Unclassifiable disputes go to manual triage; the rest to a supervisor."""
    if state["reason_code"] == "OTHER":
        return "manual_review"
    return "retrieve_rules"  # Next node is to retrieve rules before supervisor review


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


def file_dispute(state: DisputeState) -> dict:
    """Terminal: file with Visa (placeholder for the real API call)."""
    return {"status": "filed"}


def reject(state: DisputeState) -> dict:
    """Terminal: supervisor rejected (placeholder for logging / notifying the cardholder)."""
    return {"status": "rejected"}


def escalate(state: DisputeState) -> dict:
    """Terminal: reviewers disagreed (placeholder for whoever settles it)."""
    return {"status": "escalated"}


def manual_review(state: DisputeState) -> dict:
    """Terminal: hand off to a human analyst (placeholder for a triage queue)."""
    return {"status": "needs_manual_triage"}


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Wire the nodes above into the dispute flow."""
    builder = StateGraph(DisputeState)

    builder.add_node("intake", intake)
    builder.add_node("classify", classify)
    builder.add_node("supervisor_review", supervisor_review)
    builder.add_node("file_dispute", file_dispute)
    builder.add_node("reject", reject)
    builder.add_node("manual_review", manual_review)
    builder.add_node("escalate", escalate)
    builder.add_node("retrieve_rules", retrieve_rules)
    builder.add_node("gather_evidence", gather_evidence)
    builder.add_node("assess", assess)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "classify")
    builder.add_conditional_edges("classify", route_after_classify)
    builder.add_edge("retrieve_rules", "gather_evidence")
    builder.add_edge("gather_evidence", "assess")
    builder.add_edge("assess", "supervisor_review")
    # Including itself: that loop is the second review round
    builder.add_conditional_edges("supervisor_review", route_after_review,
                                  ["supervisor_review", "file_dispute", "reject", "escalate"])
    builder.add_edge("file_dispute", END)
    builder.add_edge("reject", END)
    builder.add_edge("manual_review", END)
    builder.add_edge("escalate", END)

    return builder


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

# (complaint, expected reason code) pairs used by `run`
TEST_CASES = [
    (
        "I ordered a jacket three weeks ago. Tracking says delivered but I never received it.",
        "13.1",
    ),
    (
        "There's a charge from an electronics store in Lagos. I've never been to Nigeria and didn't buy anything.",
        "10.4",
    ),
    (
        "I was charged twice for the same dinner, two identical amounts a minute apart.",
        "12.6",
    ),
    (
        "The laptop arrived with a cracked screen and doesn't turn on.",
        "13.3",
    ),
    (
        "I cancelled my gym membership in August but they still charged me in September.",
        "OTHER",
    ),
    (
        "Ordered a blue sofa, got a grey one, and it arrived two weeks late.",
        "13.3",
    ),
    (
        "My son used my card to buy game credits without asking me.",
        "OTHER",
    ),
]


def thread_config(dispute_id: str) -> dict:
    """Each dispute is its own checkpoint thread, keyed by dispute_id."""
    return run_config(dispute_id, "dispute-inspect")


# The mock bank's data is frozen at this time (bank/seed.py NOW). Disputes run with `try`
# are stamped with it, so the merchant stats window lines up with the seeded disputes.
SEED_NOW = "2026-11-01T00:00:00+00:00"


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


def try_one(graph, transaction_id: str, complaint: str):
    """Run one complaint about a mock-bank transaction through the graph."""
    dispute_id = str(uuid.uuid4())
    try:
        result = submit_dispute(graph, complaint, transaction_id, run_config(dispute_id, "dispute-try"),
                                dispute_id=dispute_id, received_at=SEED_NOW)
    except ValueError as e:
        print(f"Refused: {e}")
        return
    print(f"Dispute ID: {dispute_id}")
    print(f"Reason code: {result['reason_code']} (confidence {result['confidence']})")
    print(f"Status: {result.get('status', 'awaiting_review')}")


def run_tests(graph):
    """Push every test complaint through the graph and score the classifications."""
    passed = 0
    for complaint, expected in TEST_CASES:
        dispute_id = str(uuid.uuid4())
        # No transaction: these test complaints only exercise classification
        result = submit_dispute(graph, complaint, None, run_config(dispute_id, "dispute-run"),
                                dispute_id=dispute_id)

        is_pass = result["reason_code"] == expected
        passed += is_pass

        print(f"Dispute ID: {dispute_id}")
        print(f"Complaint: {complaint}")
        print(f"Expected: {expected}")
        print(f"Got: {result['reason_code']}")
        print("PASS" if is_pass else "FAIL")
        print(f"Confidence: {result['confidence']}")
        print(f"Rationale: {result['rationale']}")
        # Disputes paused at supervisor_review have no status yet
        print(f"Status: {result.get('status', 'awaiting_review')}")
        print("---")
    print(f"Total score: {passed}/{len(TEST_CASES)}")


def inspect(graph, dispute_id):
    """Print a dispute's current state, then every checkpoint it passed through."""
    config = thread_config(dispute_id)
    state = graph.get_state(config)
    if not state.values:
        print(f"No dispute found for {dispute_id}")
        return

    print(state.values)
    for snapshot in graph.get_state_history(config):
        print(f"Snapshot: {snapshot.next}, Values: {snapshot.values}")


def review(graph, dispute_id, decision, actor):
    """Record the supervisor's decision in the audit log, then resume the dispute paused
    at supervisor_review with it."""
    if decision not in ("approve", "reject"):
        print(f"Invalid decision: {decision}. Must be 'approve' or 'reject'.")
        return
    if not actor.strip():
        print("A reviewer is required: --as <name>")
        return

    config = run_config(dispute_id, "dispute-review")
    state = graph.get_state(config)
    if not state.values:
        print(f"No dispute found for {dispute_id}")
        return
    if state.next != ("supervisor_review",):
        print(f"{dispute_id} is not awaiting review (status: {state.values.get('status')})")
        return
    # The node enforces this too (and raises); here it's a clean message instead of a trace
    if actor in {r["actor"] for r in state.values.get("reviews", [])}:
        print(f"Refused: {actor} has already reviewed {dispute_id}. "
              "The second review must be by a different person.")
        return

    outcome = resume_and_record(graph, config, dispute_id, decision, actor, state)
    if "refused" in outcome:
        print(f"{outcome['refused']}\nAudit row {outcome['voided_row']} voided. "
              f"{dispute_id} is still awaiting review.")
        return
    result = outcome["state"]
    status = result.get("status") or f"awaiting second review ({len(result['reviews'])} of 2 so far)"
    print(f"Status for {dispute_id}: {status}")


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


def print_case_file(case: dict | None):
    """Most trusted first: the verdict and checks are facts computed in code, then the
    recommendation and who set it, and last the model's own summary."""
    if case is None:
        print("Case file: (none recorded)")      # paused before assess existed
        return
    print(f"Verdict: {case['verdict'].upper()}")
    for c in case["checks"]:
        print(f"  ✓ {c['result']}  {c['check']}: {c['detail']}")
    if not case["checks"]:
        print("  (no checks raised)")

    source = case.get("decided_by", "model")        # case files from before decided_by: the model's
    print(f"Recommendation: {case['recommendation']}  (set by {source}: verdict is {case['verdict']})")

    print(f"Summary: {case['summary']}")
    print(f"Case file written by: {case.get('model') or '(not recorded)'}")

    print("Requirements:")
    for r in case["requirements"]:
        # citation_valid is False only when the verifier failed it; older case files lack it
        flag = "  ⚠ CITATION NOT IN RULES SENT" if r.get("citation_valid") is False else ""
        lines = textwrap.wrap(f"{r['requirement']} ({r['citation']}){flag}", width=60)
        who = r.get("provided_by", "")             # older case files lack it
        print(f"  {'[' + r['status'] + ']':<18}{lines[0]:<62}{who}".rstrip())
        for line in lines[1:]:
            print(f"  {'':<18}{line}")
    print(f"Gaps: {'none' if not case['gaps'] else ''}")
    for gap in case["gaps"]:
        print(f"  - {gap}")


def show(graph, dispute_id):
    config = {"configurable": {"thread_id": dispute_id}}
    state = graph.get_state(config)
    if not state.values:
        print(f"No dispute found for {dispute_id}")
        return
    if state.next != ("supervisor_review",):
        print(f"{dispute_id} is not awaiting review (status: {state.values.get('status')})")
        return
    payload = state.tasks[0].interrupts[0].value
    # From the payload only, so both reviewers see the same banner and the review stays blind
    parts = fallback_parts(payload.get("classify_model"), payload.get("case_file"))
    if parts:
        rule = "This dispute needs two reviews." if FALLBACK_NEEDS_FOUR_EYES else ""
        print(f"⚠ FALLBACK MODEL: the {' and '.join(parts)} were written by {FALLBACK_MODEL}, "
              f"not the primary. {rule}".rstrip() + "\n")
    print(f"Dispute ID: {payload['dispute_id']}")
    print(f"Reason code: {payload['reason_code']}")
    print(f"Rationale: {payload['rationale']}")
    # .get: disputes paused before the fallback existed don't record a model
    print(f"Classified by: {payload.get('classify_model') or '(not recorded)'}")
    print()
    print_case_file(payload.get("case_file"))
    print()
    print("Sources:")
    for source in payload["sources"]:
        print(f"  {source}")
    print("Evidence:")
    # .get: disputes paused before evidence existed have none in their payload
    for line in payload.get("evidence", ["(none recorded)"]):
        print(f"  {line}")


USAGE = ("Usage: python main.py run | inspect <dispute_id> | review <dispute_id> <approve|reject> --as <name>"
         " | show <dispute_id> | try <transaction_id> \"<complaint>\"")


def main(argv):
    """Dispatch the CLI command against a graph backed by the SQLite checkpointer."""
    command, args = (argv[0], argv[1:]) if argv else (None, [])

    with open_storage() as checkpointer:
        graph = build_graph().compile(checkpointer=checkpointer)
        try:
            if command == "run":
                run_tests(graph)
            elif command == "inspect" and len(args) == 1:
                inspect(graph, args[0])
            elif command == "review" and len(args) == 4 and args[2] == "--as":
                review(graph, args[0], args[1], args[3])
            elif command == "show" and len(args) == 1:
                show(graph, args[0])
            elif command == "try" and len(args) == 2:
                try_one(graph, args[0], args[1])
            else:
                print(USAGE)
                sys.exit(1)
        finally:
            get_client().shutdown()   # flush traces on the way out, even on error


if __name__ == "__main__":
    main(sys.argv[1:])
