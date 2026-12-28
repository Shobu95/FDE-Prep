import bisect
import json
import re
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from disputes.rules import INDEX_FILE, SEARCHES

PDF_PATH = "data/visa_dispute_guidelines.pdf"
DB_DIR = "chroma_db"
DOC_VERSION = "October 2026"

HEADING = re.compile(r"^Condition (\d{2}\.\d{1,2}) — (.+?)\s*$")

# Remove entries if Visa fixes the doc.
TITLE_OVERRIDES = {
    # Source mislabels 13.1 as "Invalid Data" (that's 12.7, p.51). Verified against body, p.55.
    "13.1": "Merchandise/Services Not Received",
    # Source duplicates 10.1's heading on 10.3. Verified against body, p.19.
    "10.3": "Other Fraud – Card-Present Environment",
}


# Page indexes (0-based) bounding the condition sections. Index 3 is the TOC,
# whose entries also match HEADING; index 82 is "Key Takeaways for Consumer
# Disputes", followed by CE3.0 (not a condition).
TOC_PAGE = 3
FIRST_CONDITION_PAGE = 22  # Condition 10.1
LAST_CONDITION_PAGE = 81   # Condition 13.9


# Chapters outside the condition pages that conditions point to. "pages" are
# 0-based indexes; "stop" is the next heading, or None to run to the last page.
EXTRA_SECTIONS = [
    {"id": "GG-REFUND", "title": "If You’ve Already Issued a Refund or Reversal",
     "pages": (14, 14), "stop": "If the Customer No Longer Disputes the Transaction",
     "applies_to": "ALL"},
    {"id": "GG-WITHDRAWN", "title": "If the Customer No Longer Disputes the Transaction",
     "pages": (14, 15), "stop": None, "applies_to": "ALL"},
    {"id": "CE3.0", "title": "Compelling Evidence 3.0 (CE3.0)",
     "pages": (83, 89), "stop": None, "applies_to": "10.4"},
]


def clean(text: str) -> str:
    text = text.replace("\u2011", "-").replace("\u2212", "-").replace("\xa0", " ")
    # First two lines are the page header: guide title, then date/classification/page no.
    return "\n".join(text.splitlines()[2:])


def extract_sections(pages) -> list[dict]:
    sections = []
    current = None
    for i, page in enumerate(pages):
        if i < FIRST_CONDITION_PAGE:
            continue
        if i > LAST_CONDITION_PAGE:
            break
        printed_page = int(page.metadata["page_label"])
        for line in clean(page.page_content).splitlines():
            match = HEADING.match(line)
            if match:
                if current:
                    sections.append(current)
                code, title = match.groups()
                if code in TITLE_OVERRIDES:
                    print(f"WARNING: overriding title for {code}: "
                          f"{title!r} -> {TITLE_OVERRIDES[code]!r}")
                    title = TITLE_OVERRIDES[code]
                current = {"code": code, "title": title, "page": printed_page,
                           "header": f"Condition {code} — {title}",
                           "applies_to": code, "lines": [], "line_pages": []}
            elif current:
                current["lines"].append(line)
                current["line_pages"].append(printed_page)
    if current:
        sections.append(current)
    return sections


def extract_extra(pages, spec) -> dict:
    first, last = spec["pages"]
    section = {"code": spec["id"], "title": spec["title"], "header": spec["title"],
               "applies_to": spec["applies_to"], "lines": [], "line_pages": []}
    collecting = False
    for page in pages[first:last + 1]:
        printed_page = int(page.metadata["page_label"])
        for line in clean(page.page_content).splitlines():
            stripped = line.strip()
            if stripped == spec["title"]:
                collecting = True
                section["page"] = printed_page
                continue
            if collecting and spec["stop"] and stripped == spec["stop"]:
                return section
            if collecting:
                section["lines"].append(line)
                section["line_pages"].append(printed_page)
    return section


def validate(sections, pages) -> None:
    by_title = {}
    for s in sections:
        by_title.setdefault(s["title"], []).append(s["code"])
    for title, codes in by_title.items():
        if len(codes) > 1:
            print(f"WARNING: duplicate title {title!r} on {', '.join(codes)}")

    sizes = {s["code"]: sum(len(line) for line in s["lines"]) for s in sections}
    avg = sum(sizes.values()) / len(sizes)
    for code, size in sizes.items():
        if size > 2 * avg or size < 0.3 * avg:
            print(f"WARNING: {code} is {size} chars (avg {avg:.0f})")

    toc_codes = set(re.findall(r"Condition (\d{2}\.\d{1,2}) —", pages[TOC_PAGE].page_content))
    extracted = {s["code"] for s in sections}
    if toc_codes - extracted:
        print(f"WARNING: in TOC but not extracted: {sorted(toc_codes - extracted)}")
    if extracted - toc_codes:
        print(f"WARNING: extracted but not in TOC: {sorted(extracted - toc_codes)}")
    print(f"TOC check: {len(toc_codes)} in TOC, {len(extracted)} extracted")


def build_chunks(sections) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=True
    )
    chunks = []
    for s in sections:
        header = s["header"]
        text ="\n".join(s["lines"])

        # Character offset where each line begins, so a chunk's start/end
        # offsets can be mapped back to a line and from there to its page.
        offsets, pos = [], 0
        for line in s["lines"]:
            offsets.append(pos)
            pos += len(line) + 1

        for i, piece in enumerate(splitter.create_documents([text])):
            start = piece.metadata["start_index"]
            end = start + len(piece.page_content) - 1  # last char, inclusive
            first = s["line_pages"][bisect.bisect_right(offsets, start) - 1]
            last = s["line_pages"][bisect.bisect_right(offsets, end) - 1]
            chunks.append(Document(
                page_content=header + "\n" + piece.page_content,
                metadata={"reason_code": s["code"], "title": s["title"],
                          "page_start": first, "page_end": last,
                          "chunk_index": i, "applies_to": s["applies_to"],
                          "section_type": "guidance" if s["code"] in {e["id"] for e in EXTRA_SECTIONS}
                                          else "condition",
                          "doc_version": DOC_VERSION},
            ))
    return chunks


def export_index(db: Chroma) -> None:
    """Write rules_index.json: every chunk (text and all metadata, in the order Chroma
    returns them) and the chunk IDs that answer each fixed search in rules.SEARCHES. The
    agent reads only this file, so it needs no Chroma, embedding model or torch at run time."""
    data = db.get(include=["documents", "metadatas"])
    chunks = [{"id": i, "text": doc, "metadata": meta}
              for i, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])]
    searches = []
    for query, section, k in SEARCHES:
        hits = db.similarity_search(query, k=k, filter={"reason_code": section})
        searches.append({"query": query, "section": section, "k": k, "ids": [h.id for h in hits]})
        print(f"Search saved: {section} k={k} -> chunks {sorted(h.metadata['chunk_index'] for h in hits)}")
    INDEX_FILE.write_text(json.dumps({"doc_version": DOC_VERSION, "chunks": chunks,
                                      "searches": searches}, indent=1, ensure_ascii=False))
    print(f"Exported {len(chunks)} chunks and {len(searches)} search(es) to {INDEX_FILE.name}")


if __name__ == "__main__":
    pages = PyPDFLoader(PDF_PATH).load()
    sections = extract_sections(pages)
    validate(sections, pages)
    for s in sections:
        print(f"{s['code']:<6}{s['title']:<60}p.{s['page']}")
    extras = [extract_extra(pages, spec) for spec in EXTRA_SECTIONS]
    chunks = build_chunks(sections + extras)
    print(f"{len(chunks)} chunks")

    shutil.rmtree(DB_DIR, ignore_errors=True)
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    db = Chroma.from_documents(chunks, embeddings,
                               persist_directory=DB_DIR, collection_name="visa_rules")
    print(f"Stored in Chroma: {len(db.get()['ids'])}")
    export_index(db)
    print("Ingested.")