
import unittest

from validators import (
    words_to_number,
    validate_fields,
    validate_date,
    validate_ifsc,
    validate_micr,
    validate_cheque_number,
    validate_amount,
    validate_amount_words,
    validate_amount_match,
)


class ValidatorTests(unittest.TestCase):

    def setUp(self):
        self.valid_fields = {
            "bank_name": "HDFC Bank",
            "cheque_number": "123456",
            "date": "09/12/2026",
            "payee": "Sample Person",
            "amount_numeric": "1250",
            "amount_words": "One thousand two hundred fifty only",
            "ifsc": "HDFC0001234",
            "micr": "123456789",
        }

    # ------------------------------------------
    # VALID DATA TESTS
    # ------------------------------------------

    def test_valid_formats(self):
        result = validate_fields(self.valid_fields)

        self.assertEqual(
            result["ifsc"],
            "IFSC format looks valid."
        )

        self.assertEqual(
            result["micr"],
            "MICR has the expected 9-digit format."
        )

        self.assertEqual(
            result["amount_numeric"],
            "Positive numeric amount."
        )

        self.assertEqual(
            result["amount_match"],
            "Amount numeric and amount in words match."
        )

    def test_valid_date_formats(self):
        self.assertEqual(
            validate_date("09/12/2026"),
            "Valid calendar date."
        )

        self.assertEqual(
            validate_date("09-12-2026"),
            "Valid calendar date."
        )

        self.assertEqual(
            validate_date("09.12.2026"),
            "Valid calendar date."
        )

    def test_valid_amount_with_currency(self):
        self.assertEqual(
            validate_amount("INR 1,250.50"),
            "Positive numeric amount."
        )

        self.assertEqual(
            validate_amount("Rs. 1250"),
            "Positive numeric amount."
        )

    # ------------------------------------------
    # INVALID DATA TESTS
    # ------------------------------------------

    def test_invalid_ifsc(self):
        result = validate_ifsc("BADCODE")

        self.assertIn("Invalid", result)

    def test_invalid_micr(self):
        result = validate_micr("12345")

        self.assertIn("Invalid", result)

    def test_invalid_cheque_number(self):
        result = validate_cheque_number("123")

        self.assertIn("Invalid", result)

    def test_invalid_date(self):
        result = validate_date("31/02/2026")

        self.assertIn("Invalid", result)

    def test_missing_date(self):
        result = validate_date("")

        self.assertIn("Missing", result)

    # ------------------------------------------
    # AMOUNT VALIDATION TESTS
    # ------------------------------------------

    def test_zero_amount(self):
        result = validate_amount("0")

        self.assertIn("greater than zero", result)

    def test_negative_amount(self):
        result = validate_amount("-500")

        self.assertIn("greater than zero", result)

    def test_invalid_amount(self):
        result = validate_amount("ABC")

        self.assertIn("invalid", result.lower())

    def test_amount_with_more_than_two_decimals(self):
        result = validate_amount("1250.567")

        self.assertIn("more than two decimal places", result)

    def test_amount_words_conversion(self):
        self.assertEqual(
            words_to_number(
                "Twelve Thousand Four Hundred Only"
            ),
            12400
        )

        self.assertEqual(
            words_to_number(
                "Eight Thousand Seven Hundred Fifty Only"
            ),
            8750
        )

    def test_amount_words_validation(self):
        result = validate_amount_words(
            "Twelve Thousand Four Hundred Only"
        )

        self.assertEqual(
            result,
            "Amount in words can be interpreted."
        )

    def test_invalid_amount_words(self):
        result = validate_amount_words("Some random text")

        self.assertIn("could not be interpreted", result)

    def test_matching_amounts(self):
        result = validate_amount_match(
            "12400",
            "Twelve Thousand Four Hundred Only"
        )

        self.assertEqual(
            result,
            "Amount numeric and amount in words match."
        )

    def test_mismatching_amounts(self):
        result = validate_amount_match(
            "15000",
            "Twelve Thousand Four Hundred Only"
        )

        self.assertIn("AMOUNT MISMATCH", result)

    # ------------------------------------------
    # OCR EVIDENCE TESTS
    # ------------------------------------------

    def test_corrected_ifsc_requires_manual_review(self):
        evidence = {
            "evidence_type": "corrected",
            "confidence": 0.85,
            "status": "OCR corrected"
        }

        result = validate_ifsc(
            "RIVR0000456",
            evidence
        )

        self.assertIn("OCR CORRECTION", result)
        self.assertIn("Manual verification", result)

    def test_low_confidence_ifsc_requires_review(self):
        evidence = {
            "evidence_type": "exact",
            "confidence": 0.41,
            "status": "Exact OCR evidence"
        }

        result = validate_ifsc(
            "RIVR0000456",
            evidence
        )

        self.assertIn("LOW OCR CONFIDENCE", result)

    def test_high_confidence_ifsc_passes(self):
        evidence = {
            "evidence_type": "exact",
            "confidence": 0.95,
            "status": "Exact OCR evidence"
        }

        result = validate_ifsc(
            "HDFC0001234",
            evidence
        )

        self.assertEqual(
            result,
            "IFSC format looks valid."
        )

    # ------------------------------------------
    # COMPLETE FIELD VALIDATION TESTS
    # ------------------------------------------

    def test_missing_fields_are_reported(self):
        result = validate_fields({})

        self.assertIn("Missing", result["date"])
        self.assertIn("Missing", result["ifsc"])
        self.assertIn("Missing", result["micr"])
        self.assertIn("Missing", result["cheque_number"])
        self.assertIn("Missing", result["amount_numeric"])
        self.assertIn("Missing", result["amount_words"])
        self.assertIn("Missing", result["bank_name"])
        self.assertIn("Missing", result["payee"])

    def test_complete_validation_handles_non_dictionary(self):
        result = validate_fields(None)

        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
