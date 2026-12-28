"""The dispute flow: which nodes run, in what order.

Flow: intake -> classify -> (retrieve_rules -> gather_evidence -> assess
      -> supervisor_review -> file_dispute | reject | escalate) | manual_review

Each node receives the full state and returns only the keys it changes. The names given to
add_node are stored with every paused dispute: renaming one strands them."""
from langgraph.graph import END, START, StateGraph

from disputes.assess import assess
from disputes.classify import classify, intake
from disputes.evidence import gather_evidence
from disputes.review import route_after_review, supervisor_review
from disputes.rules import retrieve_rules
from disputes.state import DisputeState


def route_after_classify(state: DisputeState) -> str:
    """Unclassifiable disputes go to manual triage; the rest to a supervisor."""
    if state["reason_code"] == "OTHER":
        return "manual_review"
    return "retrieve_rules"  # Next node is to retrieve rules before supervisor review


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
