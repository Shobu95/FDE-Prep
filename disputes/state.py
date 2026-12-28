"""The state every node reads and writes.

Disputes paused in the live database resume by these keys: renaming one strands them."""
import operator
from typing import Annotated, TypedDict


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
