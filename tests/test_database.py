
import unittest
import tempfile

from pathlib import Path
from unittest.mock import patch

import database

from database import (
    init_db,
    save_record,
    get_records,
    find_duplicate_record,
    DuplicateRecordError,
)


class DatabaseTests(unittest.TestCase):

    def setUp(self):
        # Create an isolated temporary database for every test.
        self.temp_directory = tempfile.TemporaryDirectory()

        self.db_path = (
            Path(self.temp_directory.name) / "test_cheques.db"
        )

        self.db_patcher = patch.object(
            database,
            "DB_PATH",
            self.db_path
        )

        self.db_patcher.start()

        init_db()

        self.valid_fields = {
            "bank_name": "RIVERBEND TEST BANK",
            "cheque_number": "735190",
            "date": "27/08/2026",
            "payee": "Kiran Sharma",
            "amount_numeric": "12400",
            "amount_words": "Twelve Thousand Four Hundred Only",
            "ifsc": "RIVR0000456",
            "micr": "500654321",
        }

    def tearDown(self):
        self.db_patcher.stop()
        self.temp_directory.cleanup()

    def make_record(self, fields=None):
        return {
            "created_at": "2026-12-11T10:00:00",
            "source_filename": "sample_cheque.png",
            "reviewer": "Test Reviewer",
            "fields": fields or self.valid_fields.copy(),
            "validation": {
                "status": "passed"
            },
            "raw_text": "Sample OCR text",
        }

    # ------------------------------------------
    # DATABASE INITIALIZATION
    # ------------------------------------------

    def test_database_initializes(self):
        self.assertTrue(self.db_path.exists())

    # ------------------------------------------
    # SAVE AND RETRIEVE TESTS
    # ------------------------------------------

    def test_save_record_successfully(self):
        record_id = save_record(self.make_record())

        self.assertEqual(record_id, 1)

    def test_saved_record_can_be_retrieved(self):
        save_record(self.make_record())

        records = get_records()

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["id"], 1)

    # ------------------------------------------
    # DUPLICATE PREVENTION TESTS
    # ------------------------------------------

    def test_duplicate_cheque_is_detected(self):
        save_record(self.make_record())

        duplicate = find_duplicate_record(
            self.valid_fields
        )

        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate["id"], 1)

    def test_duplicate_cheque_cannot_be_saved_twice(self):
        save_record(self.make_record())

        with self.assertRaises(DuplicateRecordError):
            save_record(self.make_record())

        self.assertEqual(len(get_records()), 1)

    def test_duplicate_detection_ignores_case_and_extra_spaces(self):
        save_record(self.make_record())

        changed_fields = self.valid_fields.copy()

        changed_fields["bank_name"] = (
            "  riverbend   test bank  "
        )

        changed_fields["cheque_number"] = " 735190 "
        changed_fields["date"] = " 27/08/2026 "

        duplicate = find_duplicate_record(changed_fields)

        self.assertIsNotNone(duplicate)

    # ------------------------------------------
    # DIFFERENT CHEQUE TESTS
    # ------------------------------------------

    def test_different_cheque_number_is_not_duplicate(self):
        save_record(self.make_record())

        changed_fields = self.valid_fields.copy()
        changed_fields["cheque_number"] = "735191"

        duplicate = find_duplicate_record(changed_fields)

        self.assertIsNone(duplicate)

    def test_different_date_is_not_duplicate(self):
        save_record(self.make_record())

        changed_fields = self.valid_fields.copy()
        changed_fields["date"] = "28/08/2026"

        duplicate = find_duplicate_record(changed_fields)

        self.assertIsNone(duplicate)

    def test_different_bank_is_not_duplicate(self):
        save_record(self.make_record())

        changed_fields = self.valid_fields.copy()
        changed_fields["bank_name"] = "NORTHSTAR DEMO BANK"

        duplicate = find_duplicate_record(changed_fields)

        self.assertIsNone(duplicate)

    # ------------------------------------------
    # MISSING IDENTIFIER TESTS
    # ------------------------------------------

    def test_missing_identifiers_do_not_trigger_duplicate(self):
        save_record(self.make_record())

        incomplete_fields = self.valid_fields.copy()
        incomplete_fields["cheque_number"] = ""

        duplicate = find_duplicate_record(incomplete_fields)

        self.assertIsNone(duplicate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
