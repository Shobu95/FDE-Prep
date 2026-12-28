import re

from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/visa_dispute_guidelines.pdf")
pages = loader.load()

print(f"Pages: {len(pages)}")
print(pages[0].metadata)


def find_pages(condition):
    """Indexes of every page that mentions the condition (TOC, section, cross-refs)."""
    needle = f"Condition {condition}"
    return [i for i, page in enumerate(pages) if needle in page.page_content]


def find_section_start(condition):
    """Index of the page where the condition's section heading is.

    The heading is a line starting with "Condition X"; the TOC entry also starts
    that way but is padded with dot leaders, so skip lines containing "....".
    """
    needle = f"Condition {condition}" 
    for i in find_pages(condition):
        for line in pages[i].page_content.splitlines():
            if line.startswith(needle) and "...." not in line:
                return i
    return None


for condition in ["13.1", "10.4", "12.6", "13.3"]:
    print(f"Condition {condition}: pages {find_pages(condition)}, "
          f"section starts on page {find_section_start(condition)}")

start = find_section_start("13.1")
print(f"\n--- Condition 13.1 section start (page index {start}) ---")
if start is not None:
    print(pages[start].page_content)

def printed_page(page):
    """Page number printed in the header ("VISA PUBLIC  N"); None on unnumbered pages."""
    m = re.search(r"VISA PUBLIC\s+(\d+)", page.page_content)
    return int(m.group(1)) if m else None


# Q2: how do the real headings render? repr() exposes \n and \xa0.
for code in ["13.1", "10.4", "12.6", "13.3", "12.7"]:
    print(f"\n--- Raw context around every '{code}' ---")
    for p in pages:
        text = p.page_content
        idx = text.find(code)
        while idx != -1:
            print(p.metadata["page"], repr(text[max(0, idx - 40): idx + 60]))
            idx = text.find(code, idx + 1)

# Is each heading labeled correctly? 13.1 and 12.7 both read "Invalid Data".
print("\n--- Code -> heading as written -> printed page ---")
for code in ["10.4", "12.6", "12.7", "13.1", "13.3"]:
    start = find_section_start(code)
    heading = next(line.strip() for line in pages[start].page_content.splitlines()
                   if line.startswith(f"Condition {code}"))
    print(f"{code:<6}{heading:<75}{printed_page(pages[start])}")

# Q3: repeating header/footer junk shows up in the top and bottom lines.
print("\n--- Top/bottom lines of pages 10-15 ---")
for p in pages[10:16]:
    lines = p.page_content.strip().splitlines()
    print(p.metadata["page"], "TOP:", lines[:2])
    print(p.metadata["page"], "BOTTOM:", lines[-2:])
    print("---")
# Q4: where do the cross-referenced chapters start and end, and who points to them?
for needle in ["General Guidance", "CE3.0"]:
    print(f"\n--- Raw context around every '{needle}' ---")
    for p in pages:
        text = p.page_content
        idx = text.find(needle)
        while idx != -1:
            print(p.metadata["page"], repr(text[max(0, idx - 40): idx + 60]))
            idx = text.find(needle, idx + 1)

# Chapter openers sit on line 3+ after the two header lines; dividers pad with blank lines.
print("\n--- First non-blank body line of index 12-16 and 82-90 ---")
for p in pages[12:17] + pages[82:91]:
    body = [line for line in p.page_content.splitlines()[2:] if line.strip()]
    print(p.metadata["page"], printed_page(p), repr(body[0]))

# Where does General Guidance end? Chapter dividers open with blank lines, then the title.
print("\n--- First non-blank body line of index 16-22 ---")
for p in pages[16:23]:
    body = [line for line in p.page_content.splitlines()[2:] if line.strip()]
    print(p.metadata["page"], printed_page(p), repr(body[0]))

# What does each condition's "refer to General Guidance… specifically:" point to?
print("\n--- Text after 'specifically' for 10.4, 12.6, 13.1, 13.3 ---")
for idx in [32, 55, 64, 68]:
    text = pages[idx].page_content
    i = text.find("specifically")
    print(idx, repr(text[i:i + 300]))

# Pin down the two subsections conditions point to. Note the curly apostrophe (’).
print("\n--- The two cross-referenced subsections ---")
for heading in ["If You’ve Already Issued a Refund or Reversal",
                "If the Customer No Longer Disputes the Transaction"]:
    for p in pages[12:22]:
        i = p.page_content.find(heading)
        if i != -1:
            print(p.metadata["page"], repr(p.page_content[i:i + 600]))
