"""The public demo endpoints: no key, demo data only, limited starts.

Same stubs as test_api.py: the graph, the interrupt, four-eyes and the audit log are real;
the LLM and the bank aren't."""
import json
import sqlite3
from pathlib import Path

import pytest

import api
import demo
import main
import test_api
from test_api import AYESHA, as_, client, stubbed, submit  # noqa: F401  (client, stubbed: fixtures)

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
    assert before["review"]["case_file"]["verdict"] == "supported"

    r = review(client, dispute_id, "reviewer-1")
    assert (r.status_code, r.json()["status"]) == (200, "awaiting_review")
    assert client.get(f"/demo/disputes/{dispute_id}").json() == before      # still blind
    assert review(client, dispute_id, "reviewer-1").status_code == 403
    r = review(client, dispute_id, "reviewer-2")
    assert (r.status_code, r.json()["status"]) == (200, "filed")
    assert review(client, dispute_id, "reviewer-2").status_code == 409
    assert client.get(f"/demo/disputes/{dispute_id}").json() == {
        "dispute_id": dispute_id, "status": "filed", "review": None}

    with sqlite3.connect(main.AUDIT_DB) as conn:
        rows = conn.execute("SELECT actor, key_id, action FROM audit ORDER BY id").fetchall()
    assert rows == [("demo:reviewer-1", None, "approve"), ("demo:reviewer-2", None, "approve")]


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
