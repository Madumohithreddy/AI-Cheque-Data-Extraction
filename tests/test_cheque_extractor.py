
import unittest
from unittest.mock import patch
import numpy as np
import cheque_extractor as ce


class ChequeExtractionTests(unittest.TestCase):

    def test_cheque_number_extraction(self):
        self.assertEqual(ce.extract_cheque_number("Cheque No: 482731"), "482731")

    def test_cheque_number_ocr_correction(self):
        self.assertEqual(ce.extract_cheque_number("Cheque No: 48Z731"), "482731")

    def test_date_extraction(self):
        self.assertEqual(ce.extract_date("DATE: 14/03/2026"), "14/03/2026")

    def test_date_extraction_with_dashes(self):
        self.assertEqual(ce.extract_date("Date: 14-03-2026"), "14-03-2026")

    def test_payee_extraction(self):
        self.assertEqual(ce.extract_payee("PAY\nAnanya Rao\nDATE: 14/03/2026"), "Ananya Rao")

    def test_payee_rejects_irrelevant_text(self):
        self.assertEqual(ce.extract_payee("PAY\nRUPEES\nINR\nAUTHORIZED SIGNATORY"), "")

    def test_numeric_amount_with_currency(self):
        self.assertEqual(ce.extract_numeric_amount("INR 8,750.00"), "8750")

    def test_numeric_amount_with_rupees_label(self):
        self.assertEqual(ce.extract_numeric_amount("RUPEES 12,400"), "12400")

    def test_amount_words_extraction(self):
        text = "Amount in Words\nEight Thousand Seven Hundred Fifty Only\nIFSC:\nNTHR0001234"
        self.assertEqual(ce.extract_amount_words(text), "EIGHT THOUSAND SEVEN HUNDRED FIFTY ONLY")

    def test_amount_words_ocr_correction(self):
        self.assertEqual(
            ce.extract_amount_words("Txelve Thousand Four Hundred Only"),
            "TWELVE THOUSAND FOUR HUNDRED ONLY"
        )

    def test_ifsc_exact_extraction(self):
        self.assertEqual(ce.extract_ifsc("IFSC: NTHR0001234"), "NTHR0001234")

    def test_ifsc_ocr_correction(self):
        self.assertEqual(ce.extract_ifsc("IFSC: R1VR0000456"), "RIVR0000456")

    def test_ifsc_code_on_next_line(self):
        text = "IFSC:\nNTHRO001234\nMICR:\n560123456"
        self.assertEqual(ce.extract_ifsc(text), "NTHR0001234")

    def test_invalid_ifsc_is_rejected(self):
        self.assertEqual(ce.extract_ifsc("IFSC: ABC123"), "")

    def test_micr_extraction(self):
        self.assertEqual(ce.extract_micr("MICR:\n560123456"), "560123456")

    def test_micr_hicr_label_recognition(self):
        self.assertEqual(ce.extract_micr("HICR:\n500654321"), "500654321")

    def test_bank_name_extraction(self):
        self.assertEqual(
            ce.extract_bank_name("NORTHSTAR DEMO BANK\nSPECIMEN CHEQUE"),
            "NORTHSTAR DEMO BANK"
        )

    def test_amount_formatting(self):
        self.assertEqual(ce.format_amount("8,750.00"), "8750")
        self.assertEqual(ce.format_amount("12,400"), "12400")

    def test_invalid_amount_formatting(self):
        self.assertEqual(ce.format_amount("0"), "")
        self.assertEqual(ce.format_amount("-100"), "")
        self.assertEqual(ce.format_amount("invalid"), "")

    def test_money_value_normalization(self):
        self.assertEqual(ce.parse_money_value("INR 8,750.00"), ce.Decimal("8750.00"))
        self.assertEqual(ce.parse_money_value("Rs. 12,400"), ce.Decimal("12400.00"))

    def test_money_confidence_requires_currency_evidence(self):
        detections = [{
            "text": "INR 8,750.00",
            "confidence": 0.99,
            "method": "Otsu Threshold"
        }]
        scores = ce.get_amount_method_scores("8750", detections)
        self.assertIn("Otsu Threshold", scores)
        self.assertAlmostEqual(scores["Otsu Threshold"], 0.99)

    def test_money_confidence_rejects_unlabelled_number(self):
        detections = [{
            "text": "8750",
            "confidence": 0.99,
            "method": "Otsu Threshold"
        }]
        self.assertEqual(ce.get_amount_method_scores("8750", detections), {})

    def test_confidence_for_missing_field(self):
        results = ce.calculate_field_confidence({"bank_name": ""}, [])
        self.assertIsNone(results["bank_name"]["confidence"])
        self.assertEqual(results["bank_name"]["status"], "No extracted value")

    def test_exact_ifsc_evidence(self):
        detections = [{
            "text": "IFSC: NTHR0001234",
            "confidence": 0.95,
            "method": "Otsu Threshold"
        }]
        results = ce.calculate_field_confidence({"ifsc": "NTHR0001234"}, detections)
        self.assertEqual(results["ifsc"]["evidence_type"], "exact")
        self.assertGreater(results["ifsc"]["confidence"], 0)

    def test_main_extraction_returns_expected_structure(self):
        raw_text = """
        NORTHSTAR DEMO BANK
        Cheque No: 482731
        DATE: 14/03/2026
        PAY
        Ananya Rao
        RUPEES 8,750
        Eight Thousand Seven Hundred Fifty Only
        IFSC: NTHR0001234
        MICR: 560123456
        """

        detections = [
            {
                "text": "IFSC: NTHR0001234",
                "confidence": 0.95,
                "bbox": [[100, 100], [300, 100], [300, 130], [100, 130]],
                "method": "Otsu Threshold"
            },
            {
                "text": "MICR: 560123456",
                "confidence": 0.95,
                "bbox": [[100, 150], [300, 150], [300, 180], [100, 180]],
                "method": "Otsu Threshold"
            }
        ]

        method_results = {
            "Otsu Threshold": {
                "detections": detections,
                "quality": 90
            }
        }

        with patch(
            "cheque_extractor.perform_multi_ocr",
            return_value=(raw_text, detections, method_results)
        ):
            result = ce.extract_cheque(
                np.zeros((100, 100, 3), dtype=np.uint8)
            )

        expected = {
            "bank_name": "NORTHSTAR DEMO BANK",
            "cheque_number": "482731",
            "date": "14/03/2026",
            "payee": "Ananya Rao",
            "amount_numeric": "8750",
            "ifsc": "NTHR0001234",
            "micr": "560123456"
        }

        for field, value in expected.items():
            self.assertEqual(result["fields"][field], value)

        for key in ["fields", "raw_text", "detections", "field_confidence", "ocr_methods"]:
            self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main()
