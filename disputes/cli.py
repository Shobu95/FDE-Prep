"""The command line: run one dispute, inspect it, review it.

    python -m disputes.cli run                             # run every test complaint through the graph
    python -m disputes.cli inspect <dispute_id>            # show a dispute's current state and history
    python -m disputes.cli review <dispute_id> <decision> --as <name>  # approve/reject a dispute paused for review
    python -m disputes.cli show <dispute_id>               # show what the supervisor sees for a paused dispute
    python -m disputes.cli try <transaction_id> "<complaint>"  # run one dispute against a mock-bank transaction
"""
import sys
import textwrap
import uuid

from langfuse import get_client

from disputes.graph import build_graph
from disputes.llm import FALLBACK_MODEL, FALLBACK_NEEDS_FOUR_EYES
from disputes.review import fallback_parts
from disputes.service import resume_and_record, run_config, submit_dispute, thread_config
from disputes.storage import open_storage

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

# The mock bank's data is frozen at this time (bank/seed.py NOW). Disputes run with `try`
# are stamped with it, so the merchant stats window lines up with the seeded disputes.
SEED_NOW = "2026-11-01T00:00:00+00:00"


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


USAGE = ("Usage: python -m disputes.cli run | inspect <dispute_id> | review <dispute_id> <approve|reject> --as <name>"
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
