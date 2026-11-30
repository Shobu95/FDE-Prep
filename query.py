from collections import Counter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
db = Chroma(persist_directory="chroma_db", collection_name="visa_rules",
            embedding_function=embeddings)

QUESTION = "What evidence or documentation is required to respond to this dispute?"


def page_range(p):
    return (f"p.{p['page_start']}" if p["page_start"] == p["page_end"]
            else f"p.{p['page_start']}–{p['page_end']}")


def get_context(code):
    data = db.get(
        where={"applies_to": {"$in": [code, "ALL"]}},
        include=["documents", "metadatas"],
    )
    pairs = list(zip(data["documents"], data["metadatas"]))
    # condition first, then guidance; each in reading order
    pairs.sort(key=lambda p: (p[1]["section_type"] != "condition",
                              p[1]["reason_code"], p[1]["chunk_index"]))
    return pairs


for code in ["10.4", "12.6", "13.1", "13.3"]:
    pairs = get_context(code)
    total = sum(len(doc) for doc, _ in pairs)
    breakdown = Counter(meta["reason_code"] for _, meta in pairs)
    print(f"{code}: {len(pairs)} chunks, {total} chars, ~{total // 4} tokens")
    for section_id, count in breakdown.items():
        print(f"   {section_id:<13}{count}")

for code in ["10.4", "12.6", "13.1", "13.3"]:
    results =db.similarity_search_with_score(QUESTION, k=4, filter={"reason_code": code})
    print(f"\n{code}:")
    for doc, score in results:
        # Skip the "Condition X — title" header line; it's the same on every hit.
        body = doc.page_content.split("\n", 1)[1]
        print(f"  {page_range(doc.metadata):<8}", round(score, 3),
              body[:80].replace("\n", " "))
