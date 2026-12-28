import re

# 13-19 digits, optionally separated by single spaces or dashes, not part of a longer number
CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


def luhn_valid(digits: str) -> bool:
    """Luhn checksum: from the right, double every second digit (subtracting 9 when the
    result is over 9), sum everything; valid when the sum is a multiple of 10."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


EXPIRY = re.compile(
    # \b on both sides of the keyword: a whole word only, never the start of "Expected"
    r"\b(exp(?:iry|iration|ires)?\b\.?|valid\s+thr(?:u|ough)\b)\s*(?:date)?\s*(?:is|:)?\s*"
    r"\d{1,2}\s*/\s*\d{2,4}",
    re.IGNORECASE,
)
CVV = re.compile(
    r"\b(cvv2?|cvc2?|cid|security\s+code)\s*(?:is|:|#)?\s*\d{3,4}\b",
    re.IGNORECASE,
)


def mask(m: re.Match) -> str:
    """Keep the last 4 digits, so 'the card ending 1111' still works."""
    digits = re.sub(r"\D", "", m.group())
    return f"[CARD ****{digits[-4:]}]"


def redact(text: str) -> str:
    text = CARD_CANDIDATE.sub(mask, text)
    # Keep the keyword: "cvv [CVV REMOVED]" still tells the supervisor the cardholder
    # shared their security code, which is itself a fraud signal
    text = EXPIRY.sub(lambda m: f"{m.group(1)} [EXPIRY REMOVED]", text)
    text = CVV.sub(lambda m: f"{m.group(1)} [CVV REMOVED]", text)
    return text


def contains_card(text: str) -> bool:
    """Strict detector for alerting: Luhn-valid candidates only."""
    return any(luhn_valid(re.sub(r"\D", "", m.group())) for m in CARD_CANDIDATE.finditer(text))


if __name__ == "__main__":
    tests = [
        "4111 1111 1111 1111",                              # spaced, Luhn-valid
        "4111-1111-1111-1112",                              # dashed, Luhn-invalid
        "Order #4532015112830366",                          # no separators, Luhn-valid
        "my phone is 0300 1234567 8901",                    # phone, 15 digits: false positive
        "My card 4111111111111111 exp 12/27 cvv 123",       # no separators; CVV and expiry
        "I paid $1,200 on 12/03/2026",                      # must stay untouched
        # expiry and CVV
        "expiry date: 09/2028, security code is 4567",      # both removed
        "exp. 12 / 27",                                     # removed: spaces and a dot
        "I ordered 3 items on 12/27",                       # unchanged
        "I paid 123 dollars",                               # unchanged
        "Expected delivery 12/27",                          # unchanged: the trap
    ]
    for t in tests:
        print(f"{str(contains_card(t)):<6} {t!r}\n       -> {redact(t)!r}")
