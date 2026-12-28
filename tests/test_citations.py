import pytest

from disputes.assess import covered_pages, invalid_citations

# Two 10.4 chunks covering p.23 and p.23-24; nothing else was sent
RULES_SENT = [{"section": "10.4", "page_start": 23, "page_end": 23},
              {"section": "10.4", "page_start": 23, "page_end": 24}]


def test_covered_pages():
    assert covered_pages(RULES_SENT) == {"10.4": {23, 24}}


@pytest.mark.parametrize("citation, valid, reason", [
    ("10.4 p.23", True, None),
    ("10.4 p.23–24", True, None),            # en dash
    ("10.4 p.23-24", True, None),            # hyphen
    ("10.4 p.25", False, "page 25 of 10.4 was not in the rule text sent"),
    ("13.1 p.55", False, "section 13.1 was not in the rule text sent"),
    ("CE3.0 p.80", False, "section CE3.0 was not in the rule text sent"),   # dropped from the prompt
    ("see rulebook", False, "not in the form"),
])
def test_citation(citation, valid, reason):
    bad = invalid_citations([{"citation": citation}], RULES_SENT)
    if valid:
        assert bad == []
    else:
        assert len(bad) == 1 and reason in bad[0]
