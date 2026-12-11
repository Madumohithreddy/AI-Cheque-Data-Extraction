
"""Local SQLite persistence with duplicate cheque detection."""

import json
import sqlite3

from pathlib import Path
from contextlib import contextmanager


DB_PATH = Path(__file__).parent / "data" / "cheques.db"


# ==================================================
# DATABASE CONNECTION
# ==================================================

@contextmanager
def _connect():
    """
    Open a database connection, manage its transaction,
    and always close it after use.
    """

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    try:
        with conn:
            yield conn
    finally:
        conn.close()


# ==================================================
# DUPLICATE RECORD EXCEPTION
# ==================================================

class DuplicateRecordError(Exception):
    """Raised when an identical cheque record already exists."""

    def __init__(self, existing_record):

        self.existing_record = existing_record

        super().__init__(
            f"Duplicate cheque detected. "
            f"Existing record ID: {existing_record['id']}"
        )


# ==================================================
# NORMALIZE VALUES FOR COMPARISON
# ==================================================

def normalize_value(value):

    if value is None:
        return ""

    return " ".join(
        str(value).strip().casefold().split()
    )


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

def init_db():

    with _connect() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS cheque_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_filename TEXT,
                reviewer TEXT,
                fields_json TEXT NOT NULL,
                validation_json TEXT NOT NULL,
                raw_text TEXT
            )
        """)


# ==================================================
# FIND DUPLICATE CHEQUE
# ==================================================

def _find_duplicate_in_connection(conn, fields):

    bank_name = normalize_value(
        fields.get("bank_name")
    )

    cheque_number = normalize_value(
        fields.get("cheque_number")
    )

    cheque_date = normalize_value(
        fields.get("date")
    )

    # Do not perform duplicate detection when an essential
    # identifying field is missing.
    if not bank_name or not cheque_number or not cheque_date:
        return None

    rows = conn.execute("""
        SELECT
            id,
            created_at,
            source_filename,
            reviewer,
            fields_json,
            validation_json,
            raw_text
        FROM cheque_records
        ORDER BY id DESC
    """).fetchall()

    columns = [
        "id",
        "created_at",
        "source_filename",
        "reviewer",
        "fields_json",
        "validation_json",
        "raw_text"
    ]

    for row in rows:

        existing = dict(zip(columns, row))

        try:
            existing_fields = json.loads(
                existing["fields_json"]
            )

        except (TypeError, json.JSONDecodeError):
            continue

        existing_bank = normalize_value(
            existing_fields.get("bank_name")
        )

        existing_number = normalize_value(
            existing_fields.get("cheque_number")
        )

        existing_date = normalize_value(
            existing_fields.get("date")
        )

        if (
            bank_name == existing_bank
            and cheque_number == existing_number
            and cheque_date == existing_date
        ):

            existing["fields"] = existing_fields

            return existing

    return None


def find_duplicate_record(fields):

    """
    Find an existing cheque using bank name,
    cheque number and date.

    Returns the matching record as a dictionary,
    or None if no duplicate exists.
    """

    with _connect() as conn:

        return _find_duplicate_in_connection(
            conn,
            fields
        )


# ==================================================
# SAVE REVIEWED RECORD
# ==================================================

def save_record(record):

    fields = record["fields"]

    with _connect() as conn:

        # Perform duplicate detection before insertion.
        existing_record = _find_duplicate_in_connection(
            conn,
            fields
        )

        if existing_record:
            raise DuplicateRecordError(existing_record)

        cur = conn.execute("""
            INSERT INTO cheque_records
            (
                created_at,
                source_filename,
                reviewer,
                fields_json,
                validation_json,
                raw_text
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            record["created_at"],
            record.get("source_filename", ""),
            record.get("reviewer", ""),
            json.dumps(fields, ensure_ascii=False),
            json.dumps(
                record["validation"],
                ensure_ascii=False
            ),
            record.get("raw_text", "")
        ))

        return cur.lastrowid


# ==================================================
# GET SAVED RECORDS
# ==================================================

def get_records():

    with _connect() as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                id,
                created_at,
                reviewer,
                fields_json
            FROM cheque_records
            ORDER BY id DESC
        """).fetchall()

        return [
            dict(row)
            for row in rows
        ]
