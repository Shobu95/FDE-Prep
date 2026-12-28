import pytest

from disputes.classify import intake
from disputes.redact import redact
from disputes.service import submit_dispute

RAW = "Someone used my card 4111 1111 1111 1111 online"


def test_raw_card_makes_intake_raise():
    with pytest.raises(ValueError, match="bypassed submit_dispute"):
        intake({"raw_complaint": RAW})


def test_redacted_card_passes_intake():
    assert "received_at" in intake({"raw_complaint": redact(RAW)})


def test_intake_keeps_an_injected_clock():
    assert intake({"raw_complaint": "fine", "received_at": "2026-11-01T00:00:00+00:00"}) == {}


class RecordingGraph:
    """Stands in for the compiled graph: records what submit_dispute would have sent."""
    def __init__(self):
        self.calls = []

    def invoke(self, state, config):
        self.calls.append(state)
        return state


def test_submit_dispute_redacts_before_invoke():
    graph = RecordingGraph()
    submit_dispute(graph, RAW, "txn-1", {})
    assert graph.calls[0]["raw_complaint"] == "Someone used my card [CARD ****1111] online"


@pytest.mark.parametrize("complaint", ["", "   ", "\n\t "])
def test_empty_complaint_refused_before_invoke(complaint):
    graph = RecordingGraph()
    with pytest.raises(ValueError, match="Empty complaint"):
        submit_dispute(graph, complaint, "txn-1", {})
    assert graph.calls == []          # nothing stored, traced or sent
