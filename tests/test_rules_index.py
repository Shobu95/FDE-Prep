"""What the agent reads from rules_index.json.

The snapshot test pins get_rules for the four codes, and the CE3.0 search, to what the
Chroma-backed version returned before the switch (tests/fixtures/rules_snapshot.json).
A re-ingest that changes any rule (text, pages, order, or which CE3.0 chunks are picked)
fails it; if the change is intended, regenerate the snapshot on purpose. The snapshot
holds hashes, not text, so the rulebook doesn't go into git. rules_index.json is built
from the PDF, which isn't in git either, so in CI this test skips; the fake-index tests
below still check the filter, the sort and the lookup there."""
import hashlib
import json
from pathlib import Path

import pytest

from disputes import rules

SNAPSHOT = json.loads((Path(__file__).parent / "fixtures" / "rules_snapshot.json").read_text())


def digest(rule: dict) -> dict:
    return {"section": rule["section"], "pages": rule["pages"], "chunk_index": rule["chunk_index"],
            "sha256": hashlib.sha256(json.dumps(rule, sort_keys=True).encode()).hexdigest()}


needs_index = pytest.mark.skipif(not rules.INDEX_FILE.exists(),
                                 reason="rules_index.json not built (python ingestion/ingest.py; the PDF isn't in git)")


@needs_index
@pytest.mark.parametrize("code", ["10.4", "12.6", "13.1", "13.3"])
def test_get_rules_matches_snapshot(code):
    assert [digest(r) for r in rules.get_rules(code)] == SNAPSHOT["get_rules"][code]


@needs_index
def test_ce3_selection_matches_snapshot():
    got = rules.search_rules(rules.CE3_QUERY, section="CE3.0", k=5)
    assert [digest(r) for r in got] == SNAPSHOT["ce3"]


# ---------------------------------------------------------------------------
# A fake index: runs everywhere, CI included
# ---------------------------------------------------------------------------

def chunk(id, code, applies_to, index, section_type="condition"):
    return {"id": id, "text": f"{code} chunk {index}", "metadata": {
        "reason_code": code, "title": f"Title {code}", "page_start": 1, "page_end": 2,
        "chunk_index": index, "applies_to": applies_to, "section_type": section_type}}


FAKE = {
    "chunks": [
        chunk("g0", "CE3.0", "10.4", 0, "guidance"),
        chunk("a1", "13.1", "13.1", 1),
        chunk("all", "INTRO", "ALL", 0, "guidance"),
        chunk("a0", "13.1", "13.1", 0),
        chunk("b0", "12.6", "12.6", 0),
        chunk("g1", "CE3.0", "10.4", 1, "guidance"),
    ],
    "searches": [{"query": "q", "section": "CE3.0", "k": 2, "ids": ["g1", "g0"]}],
}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(rules, "_INDEX", FAKE)


def test_filter_and_sort(fake):
    # conditions first, then guidance; by section, then position; other codes left out
    got = [(r["section"], r["chunk_index"]) for r in rules.get_rules("13.1")]
    assert got == [("13.1", 0), ("13.1", 1), ("INTRO", 0)]


def test_search_is_a_lookup_in_reading_order(fake):
    assert [r["chunk_index"] for r in rules.search_rules("q", section="CE3.0", k=2)] == [0, 1]


@pytest.mark.parametrize("query, section, k", [("changed query", "CE3.0", 2), ("q", "CE3.0", 3), ("q", "12.6", 2)])
def test_unsaved_search_raises_instead_of_answering(fake, query, section, k):
    with pytest.raises(KeyError, match="re-run ingestion/ingest.py"):
        rules.search_rules(query, section=section, k=k)


def test_missing_index_says_how_to_build_it(monkeypatch):
    monkeypatch.setattr(rules, "_INDEX", None)
    with pytest.raises(FileNotFoundError, match="python ingestion/ingest.py"):
        rules.get_rules("13.1")
