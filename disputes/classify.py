"""The first two nodes: intake stamps the dispute, classify picks its Visa reason code."""
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from disputes.llm import invoke_with_fallback
from disputes.redact import contains_card
from disputes.state import DisputeState

# The Visa reason codes the LLM chooses from
REASON_CODES = """
10.4 - Fraud, card-absent: the cardholder did not make or authorize the transaction and does not know who did. Purchases by family members or anyone the cardholder gave access to the card are not 10.4. the transaction happened online, by phone, or by mail, and that fraudulent use of the card in person at a store is not 10.4
12.6 - Duplicate processing: the cardholder was charged more than once for the same single purchase. also covers being charged on the card for a purchase already paid by other means (cash, another card)
13.1 - Merchandise/services not received: the cardholder paid for a one-off purchase that the merchant never delivered or provided. Does not cover cancelled subscriptions or recurring charges. if the cardholder cancelled, it isn't 13.1 (that's 13.7)
13.3 - Not as described or defective: the merchandise arrived, but was damaged, defective, or materially different from what was ordered. counterfeit goods are excluded (Visa handles them separately, as 13.4), also covers services that were poorly performed, or caused damage
OTHER - Does not clearly fit any code above, or it is unclear whether this is a valid dispute at all.
"""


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
