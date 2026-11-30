from langchain_chroma import Chroma

_db = Chroma(persist_directory="chroma_db", collection_name="visa_rules")


def get_rules(code: str) -> list[dict]:
    data = _db.get(
        where={"applies_to": {"$in": [code, "ALL"]}},
        include=["documents", "metadatas"],
    )
    pairs = list(zip(data["documents"], data["metadatas"]))
    pairs.sort(key=lambda p: (p[1]["section_type"] != "condition",
                              p[1]["reason_code"], p[1]["chunk_index"]))
    rules = []
    for doc, meta in pairs:
        start, end = meta["page_start"], meta["page_end"]
        pages = f"p.{start}" if start == end else f"p.{start}–{end}"
        rules.append({
            "section": meta["reason_code"],
            "pages": f"p.{start}" if start == end else f"p.{start}–{end}",
            "text": doc,
            "title": meta["title"],        # new
            "page_start": start,           # new
            "page_end": end,               # new
        })
    return rules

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