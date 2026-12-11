
import json
import hashlib
from datetime import datetime

import pandas as pd
import streamlit as st

from cheque_extractor import extract_cheque
from database import (
    init_db,
    save_record,
    get_records,
    find_duplicate_record,
    DuplicateRecordError
)
from validators import validate_fields


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Cheque AI | Professional Workbench",
    page_icon="🏦",
    layout="wide"
)

init_db()

st.title("🏦 Cheque AI – Professional Extraction Workbench")

st.caption(
    "Intelligent cheque data extraction, validation, "
    "human review and record management."
)

st.warning(
    "Development prototype: use synthetic/sample cheques only. "
    "This application does not authenticate cheques, verify signatures, "
    "confirm account ownership, check funds or approve cheque clearing."
)


# ==================================================
# VALIDATION SUMMARY
# ==================================================

ATTENTION_KEYWORDS = [
    "mismatch",
    "invalid",
    "missing",
    "could not be interpreted",
    "cannot compare",
    "unrecognized",
    "must be greater",
    "more than two decimal",
    "ocr correction",
    "low ocr confidence",
    "manual verification",
    "corrected or mixed evidence",
    "review required",
    "confidence unavailable"
]


def message_needs_attention(message):

    message_lower = str(message).lower()

    return any(
        keyword in message_lower
        for keyword in ATTENTION_KEYWORDS
    )


def get_validation_summary(validation):

    passed = 0
    attention = 0

    for message in validation.values():

        if message_needs_attention(message):
            attention += 1
        else:
            passed += 1

    return len(validation), passed, attention


# ==================================================
# VALIDATION DASHBOARD
# ==================================================

def display_validation_dashboard(validation):

    total, passed, attention = get_validation_summary(validation)

    st.subheader("Validation Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total checks", total)

    with col2:
        st.metric("Passed checks", passed)

    with col3:
        st.metric("Attention required", attention)

    if attention == 0:

        st.success(
            "All automated validation checks passed. "
            "Still verify every extracted value against the cheque image."
        )

    else:

        st.warning(
            f"{attention} validation check(s) require attention. "
            "Review the highlighted fields."
        )

    st.progress(passed / total if total else 0)

    st.caption(
        f"Automated validation progress: "
        f"{passed} out of {total} checks passed."
    )

    st.divider()

    st.subheader("Detailed validation results")

    for key, message in validation.items():

        label = key.replace("_", " ").title()

        if message_needs_attention(message):

            st.warning(f"**{label}:** {message}")

        else:

            st.success(f"**{label}:** {message}")


# ==================================================
# OCR CONFIDENCE DASHBOARD
# ==================================================

def display_confidence_dashboard(field_confidence, fields):

    st.header("OCR Confidence Dashboard")

    st.caption(
        "These scores represent EasyOCR evidence for the extracted text. "
        "They are not probabilities that the extracted values are correct."
    )

    if not field_confidence:

        st.info("No field-level confidence information is available.")
        return

    rows = []

    for key, details in field_confidence.items():

        confidence = details.get("confidence")
        coverage = details.get("coverage", 0)

        rows.append({
            "Field": key.replace("_", " ").title(),
            "Extracted Value": fields.get(key, ""),
            "OCR Confidence (%)": (
                round(confidence, 2)
                if confidence is not None
                else "Unavailable"
            ),
            "Token Coverage (%)": round(coverage, 2),
            "Matched Tokens": (
                f"{details.get('matched_tokens', 0)} / "
                f"{details.get('total_tokens', 0)}"
            ),
            "Evidence Type": details.get("evidence_type", "Unknown"),
            "Status": details.get("status", "Unknown")
        })

    df = pd.DataFrame(rows)

    available_scores = [
        details["confidence"]
        for details in field_confidence.values()
        if details.get("confidence") is not None
    ]

    available_coverage = [
        details.get("coverage", 0)
        for details in field_confidence.values()
        if details.get("confidence") is not None
    ]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Fields analyzed", len(field_confidence))

    with col2:

        if available_scores:

            st.metric(
                "Average OCR evidence score",
                f"{sum(available_scores) / len(available_scores):.2f}%"
            )

        else:

            st.metric("Average OCR evidence score", "Unavailable")

    with col3:

        if available_coverage:

            st.metric(
                "Average token coverage",
                f"{sum(available_coverage) / len(available_coverage):.2f}%"
            )

        else:

            st.metric("Average token coverage", "Unavailable")

    st.divider()

    st.subheader("Field-wise confidence details")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Individual field confidence")

    for key, details in field_confidence.items():

        label = key.replace("_", " ").title()

        confidence = details.get("confidence")
        coverage = details.get("coverage", 0)

        with st.expander(label):

            st.write(
                "**Extracted value:**",
                fields.get(key, "") or "No value extracted"
            )

            if confidence is not None:

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("OCR Confidence", f"{confidence:.2f}%")

                with col2:
                    st.metric("Token Coverage", f"{coverage:.2f}%")

                st.progress(
                    max(0.0, min(1.0, confidence / 100))
                )

                if confidence < 70:

                    st.warning(
                        "Below 70% threshold. Manual verification required."
                    )

                else:

                    st.caption(
                        "Above the configured OCR review threshold. "
                        "Still compare with the original image."
                    )

                st.caption(
                    f"Matched tokens: "
                    f"{details.get('matched_tokens', 0)} / "
                    f"{details.get('total_tokens', 0)}"
                )

            else:

                st.warning(
                    "A confidence score could not be calculated."
                )

            st.write(
                "**Evidence type:**",
                details.get("evidence_type", "Unknown")
            )

            st.write(
                "**Status:**",
                details.get("status", "Unknown")
            )

    st.info(
        "A high OCR confidence score does not prove that a cheque field "
        "is genuine or correct. Always compare values with the uploaded image."
    )


# ==================================================
# FIELD REVIEW STATUS
# ==================================================

def field_needs_manual_review(details):

    confidence = details.get("confidence")

    evidence_type = str(
        details.get("evidence_type", "unknown")
    ).lower()

    status = str(
        details.get("status", "")
    ).lower()

    if confidence is None:
        return True

    if confidence < 70:
        return True

    if evidence_type in ["corrected", "mixed"]:
        return True

    if "correct" in status or "manual verification" in status:
        return True

    return False


# ==================================================
# OCR EVIDENCE VALIDATION
# ==================================================

def add_ocr_evidence_warnings(validation, field_confidence):

    updated_validation = dict(validation)

    for key, details in field_confidence.items():

        if key not in updated_validation:
            continue

        confidence = details.get("confidence")

        evidence_type = str(
            details.get("evidence_type", "unknown")
        ).lower()

        warnings = []

        if evidence_type in ["corrected", "mixed"]:

            warnings.append(
                "OCR correction required – manual verification against "
                "the original cheque image is required."
            )

        if confidence is None:

            warnings.append(
                "OCR confidence unavailable – manual verification required."
            )

        else:

            try:

                confidence_value = float(confidence)

                if confidence_value < 70:

                    warnings.append(
                        f"Low OCR confidence ({confidence_value:.2f}%) – "
                        "manual verification required."
                    )

            except (TypeError, ValueError):

                warnings.append(
                    "OCR confidence could not be interpreted – "
                    "manual verification required."
                )

        original_message = str(updated_validation[key])

        existing_lower = original_message.lower()

        new_warnings = []

        for warning in warnings:

            warning_key = warning.lower()

            if warning_key not in existing_lower:

                new_warnings.append(warning)

                existing_lower += " " + warning_key

        if new_warnings:

            updated_validation[key] = (
                original_message
                + " "
                + " ".join(new_warnings)
            )

        elif not warnings:

            status = str(
                details.get("status", "")
            ).strip()

            if status and "ocr evidence:" not in existing_lower:

                updated_validation[key] = (
                    original_message
                    + f" OCR evidence: {status}."
                )

    return updated_validation


# ==================================================
# VISUAL COMPARISON
# ==================================================

def display_visual_comparison(
    image_bytes,
    fields,
    field_confidence,
    labels
):

    st.header("3. Visual Verification")

    st.caption(
        "Compare the original cheque with the extracted values. "
        "Pay particular attention to fields marked for manual review."
    )

    image_column, details_column = st.columns([1.2, 1])

    with image_column:

        st.subheader("Original Cheque Image")

        st.image(
            image_bytes,
            use_container_width=True
        )

        st.caption(
            "Use this original image as the reference for checking every field."
        )

    with details_column:

        st.subheader("Extracted Information")

        for key, label in labels.items():

            value = fields.get(key, "")
            details = field_confidence.get(key, {})

            needs_review = field_needs_manual_review(details)

            st.markdown(f"**{label}**")

            st.write(
                str(value) if value else "No value extracted"
            )

            if needs_review:

                st.warning("Manual verification recommended")

            else:

                st.success(
                    "OCR evidence available – verify against image"
                )

            st.divider()


# ==================================================
# DUPLICATE RECORD DISPLAY
# ==================================================

def display_duplicate_record(existing_record):

    st.error(
        "Duplicate cheque detected. This record has NOT been saved again."
    )

    st.warning(
        f"An existing record matches this cheque. "
        f"Existing record ID: #{existing_record['id']}"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Existing Record ID",
            existing_record["id"]
        )

    with col2:

        st.metric(
            "Previously Saved",
            existing_record.get("created_at", "Unknown")
        )

    st.write(
        "**Original source filename:**",
        existing_record.get("source_filename") or "Not available"
    )

    st.write(
        "**Original reviewer:**",
        existing_record.get("reviewer") or "Not specified"
    )

    existing_fields = existing_record.get("fields", {})

    if existing_fields:

        st.subheader("Previously Saved Cheque Details")

        display_rows = [
            {
                "Field": key.replace("_", " ").title(),
                "Value": value
            }
            for key, value in existing_fields.items()
        ]

        st.dataframe(
            pd.DataFrame(display_rows),
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "Duplicate identification uses the combination of bank name, "
        "cheque number and cheque date. If these details belong to a "
        "different cheque, verify the original document and its identifiers."
    )


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("Project Dashboard")

    st.write("**Application:** Cheque AI")
    st.write("**OCR Engine:** EasyOCR")
    st.write("**Image Processing:** OpenCV")
    st.write("**Validation:** Advanced field and amount checks")
    st.write("**OCR Confidence:** Field-level confidence analysis")
    st.write("**Visual Review:** Original image comparison")
    st.write("**Duplicate Detection:** Bank + cheque number + date")
    st.write("**Database:** SQLite")
    st.write("**Interface:** Streamlit")

    st.divider()

    st.subheader("Processing Pipeline")

    st.write(
        "1. Image upload\n"
        "2. Image preprocessing\n"
        "3. OCR text extraction\n"
        "4. Field identification\n"
        "5. OCR confidence analysis\n"
        "6. Automatic validation\n"
        "7. Visual image comparison\n"
        "8. Human review\n"
        "9. Duplicate record detection\n"
        "10. Database storage\n"
        "11. CSV export"
    )

    st.info(
        "The first OCR run may take longer because "
        "EasyOCR may need to load its model."
    )


# ==================================================
# TABS
# ==================================================

tab_extract, tab_history, tab_about = st.tabs(
    [
        "Extract Cheque",
        "Saved Records",
        "System Architecture"
    ]
)


# ==================================================
# TAB 1: EXTRACT CHEQUE
# ==================================================

with tab_extract:

    st.header("Cheque Data Extraction")

    upload = st.file_uploader(
        "Upload a cheque image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="cheque_upload"
    )

    if upload:

        image_bytes = upload.getvalue()

        image_id = hashlib.sha256(
            image_bytes
        ).hexdigest()[:12]

        st.subheader("Uploaded Cheque")

        st.image(
            image_bytes,
            use_container_width=True
        )

        if st.button(
            "Run AI Extraction",
            type="primary"
        ):

            with st.spinner(
                "Processing image and extracting cheque information..."
            ):

                try:

                    st.session_state["latest_result"] = extract_cheque(
                        image_bytes
                    )

                    st.session_state["latest_filename"] = upload.name
                    st.session_state["latest_image_id"] = image_id
                    st.session_state["latest_image_bytes"] = image_bytes

                except Exception as exc:

                    st.error(f"Extraction error: {exc}")
                    st.stop()

        result = st.session_state.get("latest_result")

        if (
            result
            and st.session_state.get("latest_image_id") == image_id
        ):

            st.divider()

            fields = result["fields"]

            labels = {
                "bank_name": "Bank name",
                "cheque_number": "Cheque number",
                "date": "Date",
                "payee": "Payee",
                "amount_numeric": "Amount (numeric)",
                "amount_words": "Amount (words)",
                "ifsc": "IFSC",
                "micr": "MICR"
            }

            field_confidence = result.get(
                "field_confidence",
                {}
            )

            # ------------------------------------------
            # OCR CONFIDENCE
            # ------------------------------------------

            st.header("1. OCR Confidence Analysis")

            display_confidence_dashboard(
                field_confidence,
                fields
            )

            st.divider()

            # ------------------------------------------
            # AUTOMATIC VALIDATION
            # ------------------------------------------

            st.header("2. Automatic Validation")

            candidate_validation = validate_fields(fields)

            candidate_validation = add_ocr_evidence_warnings(
                candidate_validation,
                field_confidence
            )

            display_validation_dashboard(
                candidate_validation
            )

            st.divider()

            # ------------------------------------------
            # VISUAL COMPARISON
            # ------------------------------------------

            display_visual_comparison(
                image_bytes,
                fields,
                field_confidence,
                labels
            )

            st.divider()

            # ------------------------------------------
            # HUMAN REVIEW
            # ------------------------------------------

            st.header("4. Human Review")

            st.caption(
                "Compare every extracted value with the original cheque. "
                "Correct incorrect values and confirm each field individually."
            )

            st.info(
                "All eight fields must contain a value and have their "
                "confirmation boxes checked before saving."
            )

            with st.form(f"review_fields_{image_id}"):

                edited = {}
                confirmations = {}

                left, right = st.columns(2)

                for index, (key, label) in enumerate(labels.items()):

                    details = field_confidence.get(key, {})

                    needs_review = field_needs_manual_review(
                        details
                    )

                    with (left if index % 2 == 0 else right):

                        st.markdown(f"**{label}**")

                        if needs_review:

                            st.warning(
                                "Please check this field carefully."
                            )

                        else:

                            st.caption(
                                "Compare this value with the original image."
                            )

                        edited[key] = st.text_input(
                            f"Review {label}",
                            value=str(fields.get(key, "") or ""),
                            key=f"edit_{image_id}_{key}"
                        )

                        confirmations[key] = st.checkbox(
                            f"I have checked the {label.lower()} against the image",
                            value=False,
                            key=f"confirm_{image_id}_{key}"
                        )

                        st.divider()

                reviewer = st.text_input(
                    "Reviewer initials / ID",
                    key=f"reviewer_{image_id}"
                )

                save = st.form_submit_button(
                    "Validate and Save Reviewed Record",
                    type="primary"
                )

            # ------------------------------------------
            # SAVE REVIEWED RECORD
            # ------------------------------------------

            if save:

                missing_fields = [
                    labels[key]
                    for key, value in edited.items()
                    if not str(value).strip()
                ]

                unconfirmed = [
                    labels[key]
                    for key, confirmed in confirmations.items()
                    if not confirmed
                ]

                if missing_fields:

                    st.error(
                        "Record not saved. The following fields are blank:"
                    )

                    for field in missing_fields:
                        st.write(f"- {field}")

                elif unconfirmed:

                    st.error(
                        "Record not saved. Please confirm all eight fields "
                        "after comparing them with the cheque image."
                    )

                    st.write("**Fields still requiring confirmation:**")

                    for field in unconfirmed:
                        st.write(f"- {field}")

                else:

                    # ----------------------------------
                    # VALIDATE REVIEWED VALUES
                    # ----------------------------------

                    reviewed_validation = validate_fields(edited)

                    reviewed_validation = add_ocr_evidence_warnings(
                        reviewed_validation,
                        field_confidence
                    )

                    # ----------------------------------
                    # DUPLICATE CHECK
                    # ----------------------------------

                    try:

                        duplicate = find_duplicate_record(edited)

                        if duplicate:

                            display_duplicate_record(duplicate)

                        else:

                            record = {
                                "created_at": datetime.now().isoformat(
                                    timespec="seconds"
                                ),
                                "source_filename": st.session_state.get(
                                    "latest_filename",
                                    upload.name
                                ),
                                "reviewer": reviewer.strip(),
                                "fields": edited,
                                "validation": reviewed_validation,
                                "raw_text": result["raw_text"]
                            }

                            try:

                                record_id = save_record(record)

                                st.success(
                                    f"Reviewed record #{record_id} "
                                    "saved successfully."
                                )

                                st.header("5. Final Validation Report")

                                display_validation_dashboard(
                                    reviewed_validation
                                )

                            except DuplicateRecordError as duplicate_error:

                                # Additional protection if another save
                                # occurs between the lookup and insertion.

                                display_duplicate_record(
                                    duplicate_error.existing_record
                                )

                    except Exception as exc:

                        st.error(
                            f"Duplicate check or database error: {exc}"
                        )

            # ------------------------------------------
            # OCR TEXT
            # ------------------------------------------

            st.divider()

            st.header("6. OCR Technical Details")

            with st.expander("View recognized OCR text"):

                st.text_area(
                    "Extracted text",
                    result["raw_text"],
                    height=300,
                    key=f"raw_text_{image_id}"
                )

            # ------------------------------------------
            # OCR DETECTIONS
            # ------------------------------------------

            with st.expander("View OCR detections and confidence"):

                st.dataframe(
                    pd.DataFrame(result["detections"]),
                    use_container_width=True
                )

            # ------------------------------------------
            # EXTRACTED FIELD CANDIDATES
            # ------------------------------------------

            with st.expander("View extracted field candidates (JSON)"):

                st.json(fields)

            # ------------------------------------------
            # FIELD CONFIDENCE JSON
            # ------------------------------------------

            with st.expander("View field confidence data (JSON)"):

                st.json(field_confidence)

        elif result:

            st.info(
                "A different cheque image has been uploaded. "
                "Click Run AI Extraction to process this image."
            )


# ==================================================
# TAB 2: SAVED RECORDS
# ==================================================

with tab_history:

    st.header("Saved Cheque Records")

    records = get_records()

    if records:

        rows = []

        for record in records:

            fields = json.loads(
                record["fields_json"]
            )

            rows.append({
                "ID": record["id"],
                "Created": record["created_at"],
                "Reviewer": record["reviewer"],
                **fields
            })

        df = pd.DataFrame(rows)

        st.dataframe(
            df,
            use_container_width=True
        )

        st.download_button(
            "Download Records as CSV",
            df.to_csv(index=False).encode("utf-8"),
            "cheque_history.csv",
            "text/csv"
        )

        st.caption(
            "Records are stored locally in data/cheques.db. "
            "Protect this file because it may contain sensitive information."
        )

    else:

        st.info(
            "No records found. Upload and review a cheque to create a record."
        )


# ==================================================
# TAB 3: SYSTEM ARCHITECTURE
# ==================================================

with tab_about:

    st.header("System Architecture")

    st.markdown("""
    ### Technology Stack

    | Component | Technology |
    |---|---|
    | Programming language | Python |
    | User interface | Streamlit |
    | Image processing | OpenCV |
    | OCR engine | EasyOCR |
    | Data processing | Pandas |
    | Validation | Python Regex and Decimal |
    | Confidence analysis | EasyOCR detection scores |
    | Visual verification | Streamlit image comparison |
    | Duplicate detection | SQLite record lookup |
    | Database | SQLite |

    ### Processing Workflow

    1. **Image Input:** Upload a cheque image.
    2. **Preprocessing:** Improve image quality using OpenCV.
    3. **OCR:** Extract text using EasyOCR.
    4. **Field Extraction:** Identify cheque details using patterns and layout.
    5. **Confidence Analysis:** Calculate field-level OCR evidence and token coverage.
    6. **Validation:** Check dates, IFSC, MICR, cheque number and amounts.
    7. **Consistency Check:** Compare numeric amounts with written amounts.
    8. **Visual Verification:** Compare the original image with extracted values.
    9. **Human Review:** Correct fields and confirm each value.
    10. **Duplicate Detection:** Check bank name, cheque number and date.
    11. **Database:** Save reviewed records in SQLite.
    12. **Export:** Download saved records as CSV.

    ### Project Limitations

    This is an OCR and document-understanding prototype.

    OCR confidence scores indicate recognition evidence only.
    They do not guarantee that extracted information is correct.

    The application does not authenticate cheques, verify signatures,
    confirm account ownership, check available funds,
    or determine whether a cheque is payable.
    """)

    st.divider()

    st.caption(
        "Cheque AI – Advanced OCR and Data Extraction Project"
    )
