"""The public demo endpoints: no key, demo data only, limited starts.

Same stubs as test_api.py: the graph, the interrupt, four-eyes and the audit log are real;
the LLM and the bank aren't."""
import json
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from disputes import api
from disputes import demo
from disputes import main
import test_api
from disputes.assess import compute_verdict, decide
from disputes.checks import run_checks
from test_api import AYESHA, as_, client, live, stubbed, submit  # noqa: F401  (client, live, stubbed: fixtures)

CASES = Path(__file__).resolve().parent.parent / "evals" / "cases.jsonl"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    demo._starts.clear()
    for s in demo.SCENARIOS.values():       # amounts the stubbed bank answers with
        monkeypatch.setitem(test_api.AMOUNTS, s["transaction_id"], 48.50)
    monkeypatch.setitem(test_api.AMOUNTS, "txn-high-1", 1200.00)


def start(client, scenario="failing-merchant"):
    return client.post("/demo/disputes", json={"scenario": scenario})


def review(client, dispute_id, reviewer, decision="approve"):
    return client.post(f"/demo/disputes/{dispute_id}/review",
                       json={"reviewer": reviewer, "decision": decision})


def test_two_different_reviewers_file_it(client):
    r = start(client)
    assert r.status_code == 202
    dispute_id = r.json()["dispute_id"]
    before = client.get(f"/demo/disputes/{dispute_id}").json()
    assert before["status"] == "awaiting_review"
    assert before["step"] == "supervisor_review"
    assert before["two_reviews"] == ("Disputes of $500 or more need two people to review them. "
                                       "This one is for $1,200.00.")
    assert before["review"]["case_file"]["verdict"] == "supported"

    r = review(client, dispute_id, "reviewer-1")
    assert (r.status_code, r.json()["status"]) == (200, "awaiting_review")
    assert client.get(f"/demo/disputes/{dispute_id}").json() == before      # still blind
    assert review(client, dispute_id, "reviewer-1").status_code == 403
    r = review(client, dispute_id, "reviewer-2")
    assert (r.status_code, r.json()["status"]) == (200, "filed")
    assert review(client, dispute_id, "reviewer-2").status_code == 409
    assert client.get(f"/demo/disputes/{dispute_id}").json() == {
        "dispute_id": dispute_id, "status": "filed", "step": None, "two_reviews": None, "review": None}

    with sqlite3.connect(main.AUDIT_DB) as conn:
        rows = conn.execute("SELECT actor, key_id, action FROM audit ORDER BY id").fetchall()
    assert rows == [("demo:reviewer-1", None, "approve"), ("demo:reviewer-2", None, "approve")]


def test_small_disputes_need_one_approval_and_the_page_is_told_so(client):
    dispute_id = start(client, "duplicate").json()["dispute_id"]
    assert client.get(f"/demo/disputes/{dispute_id}").json()["two_reviews"] is None
    assert review(client, dispute_id, "reviewer-1").json()["status"] == "filed"


def test_step_is_the_node_running_now(live):
    http, gate = live                           # classify is held until the gate opens
    dispute_id = http.post("/demo/disputes", json={"scenario": "failing-merchant"}).json()["dispute_id"]

    def get():
        return http.get(f"/demo/disputes/{dispute_id}").json()

    deadline = time.monotonic() + 10
    while (d := get())["step"] != "classify":   # None or intake first, for a moment
        assert d["status"] == "processing" and time.monotonic() < deadline, d
        time.sleep(0.02)
    gate.set()
    while (d := get())["status"] == "processing":
        assert time.monotonic() < deadline, d
        time.sleep(0.02)
    assert (d["status"], d["step"]) == ("awaiting_review", "supervisor_review")


def test_a_real_dispute_is_unreachable(client):
    """It exists and awaits review, and every /demo route says 404, as for one that doesn't."""
    real = submit(client, "txn-large")
    url = f"/disputes/{real}"
    before = client.get(f"{url}/review", headers=as_(AYESHA)).json()

    for r in (client.get(f"/demo{url}"), review(client, real, "reviewer-1"),
              review(client, real, "reviewer-2", "reject")):
        assert (r.status_code, r.json()) == (404, {"detail": f"No dispute {real}"})

    assert client.get(url, headers=as_(AYESHA)).json()["status"] == "awaiting_review"
    assert client.get(f"{url}/review", headers=as_(AYESHA)).json() == before
    assert not Path(main.AUDIT_DB).exists()     # nothing was ever recorded


def test_every_demo_dispute_route_is_demo_only():
    """A route added later without demo_only would open the door to real disputes."""
    routes = [r for r in demo.router.routes if "{dispute_id}" in r.path]
    assert len(routes) == 2
    for r in routes:
        assert demo.demo_only in [d.call for d in r.dependant.dependencies], r.path


def test_the_demo_opens_nothing_else(client):
    dispute_id = start(client).json()["dispute_id"]
    assert client.get(f"/disputes/{dispute_id}").status_code == 401
    assert client.get(f"/disputes/{dispute_id}/review").status_code == 401


def test_unknown_demo_ids_are_404_and_leave_no_lock(client):
    assert client.get("/demo/disputes/demo-nope").status_code == 404
    assert review(client, "demo-nope", "reviewer-1").status_code == 404
    assert "demo-nope" not in api._review_locks


def test_reviewer_must_be_one_of_the_two(client):
    dispute_id = start(client).json()["dispute_id"]
    assert review(client, dispute_id, "ayesha").status_code == 422


def test_sixth_start_in_an_hour_is_429(client, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(demo.time, "monotonic", lambda: now[0])
    assert start(client, "nope").status_code == 404            # doesn't use up a start
    assert [start(client).status_code for _ in range(6)] == [202] * 5 + [429]
    demo.take_slot("someone-else")                             # their own five
    now[0] += demo.HOUR
    assert start(client).status_code == 202


def test_daily_limit_covers_all_visitors(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(demo.time, "monotonic", lambda: now[0])
    for i in range(demo.PER_DAY):
        demo.take_slot(f"visitor-{i}")
    with pytest.raises(demo.HTTPException) as e:
        demo.take_slot("one-more")
    assert e.value.status_code == 429
    now[0] += demo.DAY
    demo.take_slot("one-more")
    assert len(demo._starts) == 1


def test_scenarios_list_shows_no_transaction_ids(client):
    listed = client.get("/demo/scenarios").json()
    assert [s["name"] for s in listed] == list(demo.SCENARIOS)
    assert all(set(s) == {"name", "title", "complaint"} for s in listed)


def test_scenarios_match_the_eval_cases():
    cases = {c["id"]: c for c in map(json.loads, CASES.read_text().splitlines())}
    for name in ("fake-online", "refunded", "duplicate", "ce3"):
        case, s = cases[f"case-{name}"], demo.SCENARIOS[name]
        assert (s["transaction_id"], s["complaint"]) == (case["transaction_id"], case["complaint"])


def test_the_page_is_served_and_never_parses_api_text_as_html(client):
    """The case file is written by a model: these are the ways its text could become markup."""
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in r.text


def test_azure_visitors_are_counted_one_by_one(client, monkeypatch):
    """Azure appends the real address, so only the last entry counts: neither a shared limit
    for everyone behind the ingress, nor a new one for each address a visitor makes up."""
    monkeypatch.setenv("CONTAINER_APP_NAME", "agent")

    def start_from(forwarded):
        return client.post("/demo/disputes", json={"scenario": "failing-merchant"},
                           headers={"X-Forwarded-For": forwarded}).status_code

    assert [start_from(f"10.0.0.{i}, 203.0.113.7") for i in range(6)] == [202] * 5 + [429]
    assert start_from("203.0.113.8") == 202


def test_forwarded_header_is_ignored_outside_azure(client, monkeypatch):
    monkeypatch.delenv("CONTAINER_APP_NAME", raising=False)
    codes = [client.post("/demo/disputes", json={"scenario": "failing-merchant"},
                         headers={"X-Forwarded-For": f"203.0.113.{i}"}).status_code for i in range(6)]
    assert codes == [202] * 5 + [429]


def test_visitors_never_see_why_the_bank_failed(client, monkeypatch):
    """The supervisor does. The stub model repeats the error wherever it writes, as one could."""
    secret = "HTTPStatusError: 401 for url 'http://bank:8000/mcp'"
    evidence = {"error": f"bank unavailable: {secret}"}

    def assess(state):
        checks = run_checks("13.1", evidence)
        recommendation, finding = decide(checks, compute_verdict(checks), "13.1")
        return {"case_file": {
            "verdict": "evidence_unavailable", "recommendation": recommendation, "model": "stub",
            "checks": checks, "summary": f"{secret} Decisive finding: {finding}", "model_summary": secret,
            "requirements": [{"requirement": secret, "citation": "13.1 p.55", "status": "not_met"}],
            "gaps": [secret], "citation_errors": [secret]}}

    monkeypatch.setattr(main, "gather_evidence", lambda s: {"evidence": evidence})
    monkeypatch.setattr(main, "assess", assess)
    with TestClient(api.app) as c:                    # a new app start, so the graph gets these stubs
        dispute_id = start(c).json()["dispute_id"]
        seen = c.get(f"/demo/disputes/{dispute_id}")
        supervisor = c.get(f"/disputes/{dispute_id}/review", headers=as_(AYESHA))
    assert seen.json()["status"] == "awaiting_review"
    assert "couldn't be read" in seen.json()["two_reviews"]
    assert seen.json()["review"]["case_file"]["recommendation"] == "request_more_info"
    assert "bank:8000" not in seen.text and "HTTPStatusError" not in seen.text
    assert "bank:8000" in supervisor.text
