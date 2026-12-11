
"""
Advanced syntax and consistency validation for cheque data.

These checks do not establish cheque authenticity,
bank account ownership, available funds, or clearing status.
"""

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation


# --------------------------------------------------
# AMOUNT IN WORDS CONVERSION
# --------------------------------------------------

ONES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9
}

TEENS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19
}

TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90
}

SCALES = {
    "thousand": 1000,
    "lakh": 100000,
    "lakhs": 100000,
    "million": 1000000,
    "crore": 10000000,
    "crores": 10000000,
    "billion": 1000000000
}


def words_to_number(words):
    """Convert common English cheque amount words into a number."""

    if not words or not isinstance(words, str):
        return None

    text = words.lower().strip()

    corrections = {
        "fiftv": "fifty",
        "olye": "only",
        "oniy": "only",
        "thausand": "thousand",
        "hundered": "hundred"
    }

    for wrong, correct in corrections.items():
        text = re.sub(
            r"\b" + wrong + r"\b",
            correct,
            text
        )

    text = re.sub(r"\brupees?\b", " ", text)
    text = re.sub(r"\bonly\b", " ", text)
    text = re.sub(r"\band\b", " ", text)
    text = re.sub(r"\bpaise\b", " ", text)

    tokens = re.findall(r"[a-z]+", text)

    if not tokens:
        return None

    total = 0
    current = 0

    for word in tokens:

        if word in ONES:
            current += ONES[word]

        elif word in TEENS:
            current += TEENS[word]

        elif word in TENS:
            current += TENS[word]

        elif word == "hundred":
            if current == 0:
                return None
            current *= 100

        elif word in SCALES:
            if current == 0:
                return None
            total += current * SCALES[word]
            current = 0

        else:
            return None

    return total + current


# --------------------------------------------------
# DATE VALIDATION
# --------------------------------------------------

def validate_date(date_value):

    if not date_value:
        return "Missing – review manually."

    if not isinstance(date_value, str):
        return "Invalid date value – verify."

    formats = [
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y"
    ]

    for fmt in formats:
        try:
            datetime.strptime(date_value.strip(), fmt)
            return "Valid calendar date."
        except ValueError:
            continue

    return "Invalid date or unsupported date format – verify."


# --------------------------------------------------
# IFSC VALIDATION
# --------------------------------------------------

def validate_ifsc(ifsc, evidence=None):

    if not ifsc:
        return "Missing IFSC – review manually."

    if not re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", ifsc.upper()):
        return "Invalid IFSC format – verify against the cheque."

    # A valid format does not mean OCR read it correctly.
    if isinstance(evidence, dict):
        evidence_type = str(
            evidence.get("evidence_type", "")
        ).lower()

        status = str(
            evidence.get("status", "")
        ).lower()

        if (
            evidence_type == "corrected"
            or "corrected" in status
            or "character correction" in status
        ):
            return (
                "OCR CORRECTION – IFSC format looks valid, "
                "but OCR character correction was required. "
                "Manual verification against the cheque image is required."
            )

        confidence = evidence.get("confidence")

        if confidence is not None:
            try:
                confidence_value = float(confidence)

                if confidence_value < 0.70:
                    return (
                        "LOW OCR CONFIDENCE – IFSC format looks valid, "
                        "but manual verification is recommended."
                    )
            except (TypeError, ValueError):
                pass

    return "IFSC format looks valid."


# --------------------------------------------------
# MICR VALIDATION
# --------------------------------------------------

def validate_micr(micr):

    if not micr:
        return "Missing MICR – review manually."

    if re.fullmatch(r"\d{9}", micr):
        return "MICR has the expected 9-digit format."

    return "Invalid MICR – expected exactly 9 digits."


# --------------------------------------------------
# CHEQUE NUMBER VALIDATION
# --------------------------------------------------

def validate_cheque_number(cheque_number):

    if not cheque_number:
        return "Missing cheque number – review manually."

    if re.fullmatch(r"\d{5,8}", cheque_number):
        return "Cheque number format looks valid."

    return "Invalid cheque number format – verify."


# --------------------------------------------------
# NUMERIC AMOUNT VALIDATION
# --------------------------------------------------

def validate_amount(amount):

    if not amount:
        return "Missing amount – review manually."

    cleaned = amount.strip().replace(",", "")
    cleaned = re.sub(
        r"^(₹|Rs\.?|INR)\s*",
        "",
        cleaned,
        flags=re.I
    )

    try:
        value = Decimal(cleaned)

        if not value.is_finite():
            return "Invalid numeric amount."

        if value <= 0:
            return "Amount must be greater than zero."

        if value.as_tuple().exponent < -2:
            return "Amount has more than two decimal places."

        return "Positive numeric amount."

    except (InvalidOperation, ValueError):
        return "Missing or invalid numeric amount – verify."


# --------------------------------------------------
# AMOUNT WORDS VALIDATION
# --------------------------------------------------

def validate_amount_words(amount_words):

    if not amount_words:
        return "Missing amount in words – review manually."

    converted = words_to_number(amount_words)

    if converted is None:
        return "Amount words could not be interpreted – verify manually."

    return "Amount in words can be interpreted."


# --------------------------------------------------
# AMOUNT CONSISTENCY CHECK
# --------------------------------------------------

def validate_amount_match(amount_numeric, amount_words):

    if not amount_numeric or not amount_words:
        return "Cannot compare – numeric amount or amount words missing."

    cleaned = amount_numeric.strip().replace(",", "")
    cleaned = re.sub(
        r"^(₹|Rs\.?|INR)\s*",
        "",
        cleaned,
        flags=re.I
    )

    try:
        numeric_value = Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return "Cannot compare – numeric amount is invalid."

    words_value = words_to_number(amount_words)

    if words_value is None:
        return "Cannot compare – amount words need manual review."

    if numeric_value != Decimal(words_value):
        return (
            f"AMOUNT MISMATCH – numeric amount is "
            f"{numeric_value}, but amount in words represents "
            f"{words_value}."
        )

    return "Amount numeric and amount in words match."


# --------------------------------------------------
# MAIN VALIDATION FUNCTION
# --------------------------------------------------

def validate_fields(fields, field_confidence=None):
    """
    Validate extracted cheque fields.

    field_confidence is optional for backward compatibility.
    It can contain the field-level OCR confidence information
    returned by cheque_extractor.py.
    """

    results = {}

    if not isinstance(fields, dict):
        fields = {}

    if not isinstance(field_confidence, dict):
        field_confidence = {}

    bank_name = str(fields.get("bank_name") or "").strip()
    cheque_number = str(fields.get("cheque_number") or "").strip()
    date_value = str(fields.get("date") or "").strip()
    payee = str(fields.get("payee") or "").strip()
    amount_numeric = str(fields.get("amount_numeric") or "").strip()
    amount_words = str(fields.get("amount_words") or "").strip()
    ifsc = str(fields.get("ifsc") or "").strip().upper()
    micr = str(fields.get("micr") or "").strip()

    # Individual field validation
    results["date"] = validate_date(date_value)

    results["ifsc"] = validate_ifsc(
        ifsc,
        field_confidence.get("ifsc")
    )

    results["micr"] = validate_micr(micr)

    results["cheque_number"] = validate_cheque_number(
        cheque_number
    )

    results["amount_numeric"] = validate_amount(
        amount_numeric
    )

    results["amount_words"] = validate_amount_words(
        amount_words
    )

    # Numeric amount versus amount in words
    results["amount_match"] = validate_amount_match(
        amount_numeric,
        amount_words
    )

    # Presence checks
    results["bank_name"] = (
        "Present – verify against image."
        if bank_name
        else "Missing bank name – review manually."
    )

    results["payee"] = (
        "Present – verify against image."
        if payee
        else "Missing payee – review manually."
    )

    return results
