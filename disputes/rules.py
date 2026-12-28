"""The Visa rule chunks the agent reads, from rules_index.json.

ingestion/ingest.py builds that file from the Chroma index: every chunk with its metadata, plus the
answers to the fixed searches the agent runs (SEARCHES). The rulebook is static and the
searches are constant, so both are worked out once at build time. At run time this module
needs no Chroma, no embedding model and no torch: get_rules is a filter over a list, and
search_rules is a lookup of chunk IDs saved by ingest.py.

tests/test_rules_index.py checks both against a snapshot of what the Chroma version
returned, so a re-ingest can't quietly change what the agent reads."""
import json
from pathlib import Path

from disputes.state import DisputeState

INDEX_FILE = Path(__file__).resolve().parent.parent / "rules_index.json"   # the repo root

CE3_QUERY = "What data must the merchant provide to qualify for Compelling Evidence 3.0?"

# The searches ingest.py runs and saves: (query, section, k). search_rules answers only these
SEARCHES = [(CE3_QUERY, "CE3.0", 5)]


def _load() -> dict | None:
    """Once, at import. Missing is not an error here: CI and the tests import this module
    without the index (it's built from the PDF, which isn't in git). Using it is."""
    return json.loads(INDEX_FILE.read_text()) if INDEX_FILE.exists() else None


_INDEX = _load()


def _index() -> dict:
    if _INDEX is None:
        raise FileNotFoundError(f"{INDEX_FILE.name} not found: build it with `python ingestion/ingest.py` "
                                "(needs requirements-dev.txt and the Visa PDF)")
    return _INDEX


def _to_rule(doc: str, meta: dict) -> dict:
    """One chunk in the shape every caller uses."""
    start, end = meta["page_start"], meta["page_end"]
    return {
        "section": meta["reason_code"],
        "pages": f"p.{start}" if start == end else f"p.{start}–{end}",
        "text": doc,
        "title": meta["title"],
        "page_start": start,
        "page_end": end,
        "chunk_index": meta["chunk_index"],
    }


def get_rules(code: str) -> list[dict]:
    """Every chunk that applies to this reason code or to all of them: conditions first,
    then by section and position. The same filter and sort the Chroma version used; the
    sort is stable, and chunks are in the order Chroma returned them, so ties come out alike."""
    chunks = [c for c in _index()["chunks"] if c["metadata"]["applies_to"] in (code, "ALL")]
    chunks.sort(key=lambda c: (c["metadata"]["section_type"] != "condition",
                               c["metadata"]["reason_code"], c["metadata"]["chunk_index"]))
    return [_to_rule(c["text"], c["metadata"]) for c in chunks]


def retrieve_rules(state: DisputeState) -> dict:
    """Look up the Visa rule chunks that apply to the classified reason code."""
    return {"rules": get_rules(state["reason_code"])}


def search_rules(query: str, section: str, k: int = 5) -> list[dict]:
    """The k chunks of one section most similar to query, in reading order, as ingest.py
    found them with the embedding model. Only searches listed in SEARCHES were saved: any
    other raises, rather than answering a changed query with the old query's chunks."""
    for saved in _index()["searches"]:
        if (saved["query"], saved["section"], saved["k"]) == (query, section, k):
            by_id = {c["id"]: c for c in _index()["chunks"]}
            hits = (_to_rule(by_id[i]["text"], by_id[i]["metadata"]) for i in saved["ids"])
            return sorted(hits, key=lambda r: r["chunk_index"])
    raise KeyError(f"No saved search for {(query, section, k)}: add it to rules.SEARCHES "
                   "and re-run ingestion/ingest.py")


def cite(rules: list[dict]) -> list[str]:
    spans = {}
    for r in rules:
        sec = r["section"]
        if sec not in spans:
            spans[sec] = [r["title"], r["page_start"], r["page_end"]]
        else:
            spans[sec][1] = min(spans[sec][1], r["page_start"])
            spans[sec][2] = max(spans[sec][2], r["page_end"])
    citations = []
    for sec, (title, start, end) in spans.items():
        pages = f"p.{start}" if start == end else f"pp.{start}–{end}"
        citations.append(f"{sec} {title}, {pages}")
    return citations


if __name__ == "__main__":
    for r in get_rules("13.1"):
        print(r["section"], r["pages"], r["text"].split("\n", 1)[1][:60])
