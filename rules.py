from langchain_chroma import Chroma

_db = Chroma(persist_directory="chroma_db", collection_name="visa_rules")
_search_db = None   # same collection plus the embedding model; built on first search_rules call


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
    data = _db.get(
        where={"applies_to": {"$in": [code, "ALL"]}},
        include=["documents", "metadatas"],
    )
    pairs = list(zip(data["documents"], data["metadatas"]))
    pairs.sort(key=lambda p: (p[1]["section_type"] != "condition",
                              p[1]["reason_code"], p[1]["chunk_index"]))
    return [_to_rule(doc, meta) for doc, meta in pairs]


def search_rules(query: str, section: str, k: int = 5) -> list[dict]:
    """The k chunks of one section most similar to query, in reading order.
    Needs the embedding model (~2s to load), so it is loaded here, the first time this
    runs, not at import: callers that only use get_rules never pay for it."""
    global _search_db
    if _search_db is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        _search_db = Chroma(persist_directory="chroma_db", collection_name="visa_rules",
                            embedding_function=HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5"))
    hits = _search_db.similarity_search(query, k=k, filter={"reason_code": section})
    return sorted((_to_rule(d.page_content, d.metadata) for d in hits), key=lambda r: r["chunk_index"])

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