"""The HTTP layer: who may call what, and the submit -> poll -> review flow.

The graph is real (routing, interrupt, four-eyes, audit log), but the nodes that would
reach an LLM, Chroma or the bank are stubbed, so this runs in CI with no secrets.
Checkpoints and the audit log go to a temp dir per test.

TestClient runs a background task before the POST returns, so the first poll already
sees awaiting_review; the poll loop is still how a real client has to do it."""
import json
import socket
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from disputes import api, graph, review as review_module, service, storage
from disputes.cli import SEED_NOW
from disputes.llm import PRIMARY_MODEL

PORTAL, AYESHA, BILAL, UNKNOWN = "key-sub-123", "key-ay-456", "key-bi-789", "key-nobody-000"
AMOUNTS = {"txn-small": 48.50, "txn-large": 1200.00}


def evidence(transaction_id: str) -> dict:
    """The full shape summarize_evidence reads, with the amount picked by transaction id."""
    return {
        "transaction": {"amount": AMOUNTS[transaction_id], "currency": "USD", "merchant_id": "m-1",
                        "channel": "online", "timestamp": "2026-10-01T12:00:00+00:00",
                        "fully_refunded": False, "card_id": "c-1"},
        "history": {"possible_duplicates": [], "prior_undisputed": [], "ce3_eligible": False},
        "prior_disputes": {"count_last_365_days": 0},
        "merchant_stats": {"disputes": 0, "distinct_cards": 0, "window_days": 30,
                           "as_of": SEED_NOW, "by_reason_code": {}},
    }


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "CHECKPOINT_DB", str(tmp_path / "checkpoints.db"))
    monkeypatch.setattr(service, "AUDIT_DB", str(tmp_path / "audit.db"))
    # build_graph looks these names up when the app starts, so the stubs are what it wires in
    monkeypatch.setattr(graph, "classify", lambda s: {
        "reason_code": "13.1", "confidence": 0.9, "rationale": "stub", "classify_model": PRIMARY_MODEL})
    monkeypatch.setattr(graph, "retrieve_rules", lambda s: {"rules": [
        {"section": "13.1", "title": "Merchandise/Services Not Received", "page_start": 5, "page_end": 6}]})
    monkeypatch.setattr(graph, "gather_evidence", lambda s: {"evidence": evidence(s["transaction_id"])})
    monkeypatch.setattr(graph, "assess", lambda s: {"case_file": {"model": PRIMARY_MODEL, "verdict": "supported"}})
    return monkeypatch


@pytest.fixture
def client(stubbed):
    with TestClient(api.app) as c:
        yield c


@pytest.fixture
def live(stubbed):
    """The app under a real uvicorn server on a free port, with classify held at a gate.

    TestClient can't show "processing": it finishes the background task before post()
    returns. A real server sends the 202 first, so a poll can catch the dispute mid-run,
    and the gate keeps it there until the test has seen it. Yields (http client, gate)."""
    gate = threading.Event()
    classify = graph.classify

    def gated(state):
        assert gate.wait(10), "test never opened the gate"
        return classify(state)

    stubbed.setattr(graph, "classify", gated)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.02)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10) as http:
            yield http, gate
    finally:
        gate.set()                      # never leave a worker thread parked on the gate
        server.should_exit = True
        thread.join(10)


def as_(key):
    return {"X-API-Key": key} if key else {}


def submit(client, transaction_id="txn-small") -> str:
    r = client.post("/disputes", headers=as_(PORTAL),
                    json={"complaint": "Paid for a jacket, never arrived.", "transaction_id": transaction_id})
    assert r.status_code == 202, r.text
    return r.json()["dispute_id"]


def poll(client, dispute_id, until="awaiting_review", tries=50) -> str:
    for _ in range(tries):
        status = client.get(f"/disputes/{dispute_id}", headers=as_(PORTAL)).json()["status"]
        if status != "processing":
            break
    assert status == until
    return status


def review(client, key, dispute_id, decision="approve"):
    return client.post(f"/disputes/{dispute_id}/review", headers=as_(key), json={"decision": decision})


# ---------------------------------------------------------------------------
# Who calls what: every cell of the permissions table
#
#                         no key  unknown  submitter  supervisor
#   GET  /health           200     200       200        200
#   POST /disputes         401     401       202        403
#   GET  /disputes/{id}    401     401       200        200
#   GET  /disputes/{id}/review   401  401    403        200
#   POST /disputes/{id}/review   401  401    403        200
# ---------------------------------------------------------------------------

ENDPOINTS = {
    "GET /health": ("get", "/health", None),
    "POST /disputes": ("post", "/disputes", {"complaint": "Never arrived.", "transaction_id": "txn-small"}),
    "GET /disputes/{id}": ("get", "/disputes/{id}", None),
    "GET /disputes/{id}/review": ("get", "/disputes/{id}/review", None),
    "POST /disputes/{id}/review": ("post", "/disputes/{id}/review", {"decision": "approve"}),
}
CALLERS = {"no key": None, "unknown key": UNKNOWN, "submitter": PORTAL, "supervisor": AYESHA}
TABLE = {
    "GET /health":                (200, 200, 200, 200),
    "POST /disputes":             (401, 401, 202, 403),
    "GET /disputes/{id}":         (401, 401, 200, 200),
    "GET /disputes/{id}/review":  (401, 401, 403, 200),
    "POST /disputes/{id}/review": (401, 401, 403, 200),
}
CELLS = [(endpoint, who, codes[i]) for endpoint, codes in TABLE.items() for i, who in enumerate(CALLERS)]


@pytest.mark.parametrize("endpoint, who, expected", CELLS, ids=[f"{e} as {w}" for e, w, _ in CELLS])
def test_who_calls_what(client, endpoint, who, expected):
    method, path, body = ENDPOINTS[endpoint]
    path = path.replace("{id}", submit(client))   # a fresh dispute awaiting review, every cell
    r = client.request(method, path, headers=as_(CALLERS[who]), json=body)
    assert r.status_code == expected, r.text


# ---------------------------------------------------------------------------
# The behaviour
#
#   Submit, then poll GET /disputes/{id}          processing -> awaiting_review
#   Unknown dispute ID                            404
#   High-value dispute: ayesha approves           200, still awaiting review
#   Same dispute: ayesha again                    403
#   Same dispute: bilal approves                  200, status filed
#   Bilal approves it again                       409
#   Audit log                                     one row per accepted review, actors from the keys
# ---------------------------------------------------------------------------

def test_submit_then_poll_goes_processing_then_awaiting_review(live):
    http, gate = live
    r = http.post("/disputes", headers=as_(PORTAL),
                  json={"complaint": "Paid for a jacket, never arrived.", "transaction_id": "txn-small"})
    assert r.status_code == 202
    dispute_id = r.json()["dispute_id"]
    assert r.headers["location"] == f"/disputes/{dispute_id}"

    seen = []

    def status():
        s = http.get(r.headers["location"], headers=as_(PORTAL)).json()["status"]
        if not seen or seen[-1] != s:
            seen.append(s)
        return s

    assert status() == "processing"            # 202 sent, classify still held at the gate
    gate.set()
    deadline = time.monotonic() + 10
    while status() == "processing":
        assert time.monotonic() < deadline, f"stuck: {seen}"
        time.sleep(0.02)
    assert seen == ["processing", "awaiting_review"]


def test_unknown_dispute_is_404(client):
    assert client.get("/disputes/nope", headers=as_(PORTAL)).status_code == 404
    assert client.get("/disputes/nope/review", headers=as_(AYESHA)).status_code == 404
    assert review(client, AYESHA, "nope").status_code == 404


def test_four_eyes_rests_on_the_key_not_the_body(client, monkeypatch):
    # Rename the key holders: if the audit log shows these names, the actor came from the
    # key lookup, since no request below sends a name (review() posts {"decision"} only)
    monkeypatch.setitem(api.KEYS, AYESHA, {"name": "ayesha.khan", "role": "supervisor"})
    monkeypatch.setitem(api.KEYS, BILAL, {"name": "bilal.ahmed", "role": "supervisor"})

    dispute_id = submit(client, "txn-large")                    # $1,200: over the $500 threshold
    poll(client, dispute_id)

    r = review(client, AYESHA, dispute_id)
    assert (r.status_code, r.json()["status"]) == (200, "awaiting_review")

    r = review(client, AYESHA, dispute_id)
    assert r.status_code == 403
    assert "already reviewed" in r.json()["detail"]

    r = review(client, BILAL, dispute_id)
    assert (r.status_code, r.json()["status"]) == (200, "filed")

    r = review(client, BILAL, dispute_id)
    assert r.status_code == 409
    assert "status: filed" in r.json()["detail"]

    with sqlite3.connect(service.AUDIT_DB) as conn:
        rows = conn.execute("SELECT actor, key_id, action FROM audit WHERE dispute_id = ? ORDER BY id",
                            (dispute_id,)).fetchall()
        everything = json.dumps(conn.execute("SELECT * FROM audit").fetchall())
    # Two accepted reviews, two rows: the 403 and the 409 were refused before anything was
    # recorded. Each names the person and fingerprints the credential that acted
    assert rows == [("ayesha.khan", api.key_id(AYESHA), "approve"),
                    ("bilal.ahmed", api.key_id(BILAL), "approve")]
    assert api.key_id(AYESHA) != api.key_id(BILAL)
    for key in api.KEYS:                                        # the keys themselves: nowhere
        assert key not in everything


def test_actor_in_the_body_is_refused_not_ignored(client):
    dispute_id = submit(client)
    r = client.post(f"/disputes/{dispute_id}/review", headers=as_(AYESHA),
                    json={"decision": "approve", "actor": "bilal"})
    assert r.status_code == 422
    assert poll(client, dispute_id) == "awaiting_review"   # nothing was recorded or resumed


def test_status_does_not_reveal_the_first_review(client):
    """Blind review: after ayesha approves a large dispute, bilal's view is the same as before."""
    dispute_id = submit(client, "txn-large")
    before = client.get(f"/disputes/{dispute_id}/review", headers=as_(BILAL)).json()
    review(client, AYESHA, dispute_id)
    after = client.get(f"/disputes/{dispute_id}/review", headers=as_(BILAL)).json()
    assert before == after
    assert "ayesha" not in json.dumps(after)
    assert client.get(f"/disputes/{dispute_id}", headers=as_(BILAL)).json()["status"] == "awaiting_review"


@pytest.mark.parametrize("second, status", [("approve", "escalated"), ("reject", "rejected")])
def test_being_asked_second_says_nothing_about_the_first_decision(client, second, status):
    """A first reject on a $1,200 dispute used to close it, so a second reviewer could work out
    that the first had approved. Now a reject and an approve look the same from outside."""
    seen = []
    for first in ("approve", "reject"):
        dispute_id = submit(client, "txn-large")
        r = review(client, AYESHA, dispute_id, first)
        screen = client.get(f"/disputes/{dispute_id}/review", headers=as_(BILAL))
        poll_reply = client.get(f"/disputes/{dispute_id}", headers=as_(BILAL))
        seen.append([(x.status_code, x.text.replace(dispute_id, "ID")) for x in (r, screen, poll_reply)])
    assert seen[0] == seen[1]
    assert r.json()["status"] == "awaiting_review"              # the reject, on the last dispute

    r = review(client, BILAL, dispute_id, second)
    assert (r.status_code, r.json()["status"]) == (200, status)


def test_demo_clock_stamps_disputes_and_its_absence_means_now(client, monkeypatch):
    def received_at():
        config = {"configurable": {"thread_id": submit(client)}}
        return datetime.fromisoformat(api.app.state.graph.get_state(config).values["received_at"])

    monkeypatch.setattr(service, "DEMO_CLOCK", SEED_NOW)
    assert received_at() == datetime.fromisoformat(SEED_NOW)
    monkeypatch.setattr(service, "DEMO_CLOCK", None)
    assert abs(datetime.now(timezone.utc) - received_at()) < timedelta(minutes=1)


def test_a_bad_demo_clock_stops_startup():
    assert api.load_clock(None) is None and api.load_clock("") is None
    assert api.load_clock(SEED_NOW) == SEED_NOW
    for bad in ("1 Nov 2026", "2026-11-01T00:00:00"):       # not ISO; no timezone
        with pytest.raises(ValueError):
            api.load_clock(bad)


def test_empty_complaint_is_422_and_nothing_is_queued(client):
    r = client.post("/disputes", headers=as_(PORTAL), json={"complaint": "   ", "transaction_id": "txn-small"})
    assert r.status_code == 422
    assert not service._accepted


def test_a_node_that_raises_shows_as_failed(client, monkeypatch):
    # supervisor_review looks summarize_evidence up when it runs, so this breaks it mid-graph
    monkeypatch.setattr(review_module, "summarize_evidence", lambda e: 1 / 0)
    dispute_id = submit(client)
    assert poll(client, dispute_id, until="failed") == "failed"
