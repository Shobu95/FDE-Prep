import pytest

from disputes.redact import contains_card, redact

# (input, redacted, contains_card before redaction)
CARDS = [
    ("4111 1111 1111 1111", "[CARD ****1111]", True),                       # spaced, Luhn-valid
    ("4111-1111-1111-1112", "[CARD ****1112]", False),                      # dashed, Luhn-invalid: masked anyway
    ("Order #4532015112830366", "Order #[CARD ****0366]", True),            # no separators
    ("my phone is 0300 1234567 8901", "my phone is [CARD ****8901]", False),  # 15 digits: accepted false positive
    ("My card 4111111111111111 exp 12/27 cvv 123",
     "My card [CARD ****1111] exp [EXPIRY REMOVED] cvv [CVV REMOVED]", True),
]

EXPIRY_CVV = [
    ("expiry date: 09/2028, security code is 4567", "expiry [EXPIRY REMOVED], security code [CVV REMOVED]"),
    ("exp. 12 / 27", "exp. [EXPIRY REMOVED]"),
]

MUST_NOT_CHANGE = [
    "I paid $1,200 on 12/03/2026",
    "I ordered 3 items on 12/27",
    "I paid 123 dollars",
    "Expected delivery 12/27",              # the trap: "exp" inside "Expected"
    "Call me on +44 20 7946 0958",          # 12 digits: too short to be a card
    "Refund of 48.50 USD on 2026-10-31",
]


@pytest.mark.parametrize("text, redacted, is_card", CARDS)
def test_cards_masked_keeping_last_four(text, redacted, is_card):
    assert contains_card(text) is is_card
    assert redact(text) == redacted


@pytest.mark.parametrize("text, redacted", EXPIRY_CVV)
def test_expiry_and_cvv_removed(text, redacted):
    assert redact(text) == redacted


@pytest.mark.parametrize("text", MUST_NOT_CHANGE)
def test_ordinary_numbers_untouched(text):
    assert redact(text) == text
    assert not contains_card(text)


@pytest.mark.parametrize("text", [t for t, _, _ in CARDS] + [t for t, _ in EXPIRY_CVV])
def test_redacted_text_never_contains_a_card(text):
    assert not contains_card(redact(text))
