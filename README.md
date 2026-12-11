# 🏦 Cheque AI – Advanced Cheque Data Extraction System

An AI-powered cheque data extraction prototype built with Python, Streamlit, OpenCV and EasyOCR. The application extracts cheque information from uploaded images, evaluates OCR evidence, validates extracted fields and supports human review before saving records.

## Project Overview

Manual cheque data entry can be time-consuming and prone to errors. This project explores how computer vision and OCR can help automate cheque information extraction while retaining human verification.

The system processes cheque images, extracts important fields, performs validation and stores reviewed records in a local SQLite database.

## Key Features

- **Image preprocessing:** Image resizing, orientation correction, deskewing and image enhancement using OpenCV.
- **Multi-method OCR:** Multiple image preprocessing variants are evaluated using EasyOCR.
- **Eight-field extraction:** Extracts bank name, cheque number, date, payee, numeric amount, amount in words, IFSC and MICR.
- **OCR confidence analysis:** Field-level OCR evidence scores and token coverage.
- **IFSC correction:** Position-aware OCR character correction with manual verification warnings.
- **Automated validation:** Checks date, IFSC, MICR, cheque number, amount format and amount consistency.
- **Human review:** Allows users to correct and individually confirm all extracted fields.
- **Visual verification:** Displays the uploaded cheque alongside extracted information.
- **Duplicate prevention:** Detects duplicate records using bank name, cheque number and cheque date.
- **Database management:** Stores reviewed cheque records in SQLite.
- **CSV export:** Exports saved records for further analysis.
- **Automated testing:** 57 unit tests covering extraction, validation and database functionality.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Image processing | OpenCV |
| OCR engine | EasyOCR |
| Data processing | Pandas |
| Numerical operations | NumPy |
| Image handling | Pillow |
| Validation | Python Regex and Decimal |
| Database | SQLite |
| Testing | Python unittest |

## System Architecture

```text
Cheque Image Upload
        |
        v
Image Preprocessing (OpenCV)
        |
        v
Multi-Method OCR (EasyOCR)
        |
        v
Cheque Field Extraction
        |
        v
OCR Confidence Analysis
        |
        v
Automated Validation
        |
        v
Amount Consistency Check
        |
        v
Visual Verification
        |
        v
Human Review and Confirmation
        |
        v
Duplicate Detection
        |
        v
SQLite Database
        |
        v
CSV Export
```

## Extracted Cheque Fields

The application extracts the following eight fields:

1. Bank Name
2. Cheque Number
3. Date
4. Payee
5. Numeric Amount
6. Amount in Words
7. IFSC Code
8. MICR Code

## Project Structure

```text
cheque_extraction_advanced/
│
├── app.py
├── cheque_extractor.py
├── validators.py
├── database.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── tests/
│   ├── test_validators.py
│   ├── test_database.py
│   └── test_cheque_extractor.py
│
└── data/
    └── cheques.db  (generated locally)
```

## Installation and Setup

### Requirements

- Windows 10/11
- Python (tested with Python 3.14.11)
- Visual Studio Code
- Internet connection for package installation and initial OCR model download

### 1. Clone the repository

```powershell
git clone https://github.com/Madumohithreddy/AI-Cheque-Data-Extraction.git
cd AI-Cheque-Data-Extraction
```

Replace `https://github.com/Madumohithreddy/AI-Cheque-Data-Extraction.git` with your actual GitHub repository URL.

### 2. Create a virtual environment

```powershell
py -m venv .venv
```

### 3. Activate the environment

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Run the application

```powershell
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Running Automated Tests

Run the complete test suite:

```powershell
python -m unittest discover -s tests -v
```

### Test Results

The project currently passes all 57 automated tests.

| Test Category | Tests Passed |
|---|---:|
| Database | 10 |
| Validation | 22 |
| OCR extraction | 25 |
| **Total** | **57/57** |

Dependency verification:

```powershell
python -m pip check
```

## OCR Confidence and Validation

The application calculates field-level OCR evidence scores and token coverage.

These scores represent EasyOCR recognition evidence. They are not probabilities that the extracted values are correct.

The validation system checks:
- Date format and calendar validity.
- IFSC format and OCR correction warnings.
- MICR format.
- Cheque number format.
- Numeric amount validity.
- Amount-in-words interpretability.
- Numeric and written amount consistency.
- Required bank name and payee fields.

Low-confidence or OCR-corrected values require careful manual verification.

## Important Limitations

This is an educational OCR and document-understanding prototype, not bank-grade software.

The application does not:
- Authenticate cheques.
- Verify signatures.
- Confirm account ownership.
- Check available account funds.
- Verify stop-payment status.
- Determine cheque clearing eligibility.

OCR can misread printed or handwritten information. Validation checks formatting and consistency, not financial authenticity.

Never use this application's output alone to authorize a payment or financial transaction.

Use synthetic or appropriately authorized test images.

## Future Improvements

- Build a larger labeled cheque image dataset.
- Train an object detection model to locate cheque fields.
- Implement field-specific OCR pipelines.
- Evaluate character error rate and field-level exact-match accuracy.
- Improve handwritten text recognition.
- Add secure authentication and role-based access.
- Introduce audit logs and data retention policies.
- Evaluate encrypted storage and secure deployment.

## Author

Developed as an advanced learning project to explore AI-based document processing, OCR, computer vision, data validation and database management.
