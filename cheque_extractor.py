
import re
import cv2
import easyocr
import numpy as np

from decimal import Decimal, InvalidOperation
from PIL import Image, ImageOps
from functools import lru_cache
from collections import Counter
from difflib import SequenceMatcher


# ==========================================================
# OCR READER
# ==========================================================

@lru_cache(maxsize=1)
def get_reader():
    return easyocr.Reader(["en"], gpu=False)


# ==========================================================
# IMAGE CONVERSION AND PREPROCESSING
# ==========================================================

def convert_to_image(image):
    if isinstance(image, Image.Image):
        result = image.copy()
    elif isinstance(image, bytes):
        import io
        result = Image.open(io.BytesIO(image))
    elif isinstance(image, np.ndarray):
        if len(image.shape) == 2:
            result = Image.fromarray(image)
        else:
            result = Image.fromarray(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            )
    else:
        raise ValueError("Unsupported image format.")

    return ImageOps.exif_transpose(result).convert("RGB")


def correct_orientation(image):
    width, height = image.size

    if height > width:
        image = image.rotate(90, expand=True)

    return image


def resize_image(image, target_width=2400):
    width, height = image.size

    if width >= target_width:
        return image

    ratio = target_width / width

    return image.resize(
        (target_width, int(height * ratio)),
        Image.Resampling.LANCZOS
    )


def correct_skew(image):
    array = np.array(image)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)

    edges = cv2.Canny(gray, 50, 150)
    coordinates = np.column_stack(np.where(edges > 0))

    if len(coordinates) < 100:
        return image

    angle = cv2.minAreaRect(coordinates)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) > 7:
        return image

    height, width = gray.shape
    center = (width // 2, height // 2)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(
        array,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return Image.fromarray(rotated)


def enhance_image(image):
    array = np.array(image)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(gray)


def create_preprocessing_variants(image):
    image = convert_to_image(image)
    image = correct_orientation(image)
    image = correct_skew(image)
    image = resize_image(image)

    enhanced = enhance_image(image)

    sharpen_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    sharpened = cv2.filter2D(
        enhanced, -1, sharpen_kernel
    )

    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    otsu = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    sharpened_adaptive = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    return {
        "Enhanced Grayscale": enhanced,
        "Sharpened Image": sharpened,
        "Adaptive Threshold": adaptive,
        "Otsu Threshold": otsu,
        "Sharpened Adaptive": sharpened_adaptive
    }


def preprocess_image(image):
    return create_preprocessing_variants(image)[
        "Enhanced Grayscale"
    ]


# ==========================================================
# OCR HELPERS
# ==========================================================

def detections_from_reader(processed_image, method_name):
    reader = get_reader()

    results = reader.readtext(
        processed_image,
        detail=1,
        paragraph=False
    )

    detections = []

    for result in results:
        if len(result) < 3:
            continue

        bbox, text, confidence = result

        detections.append({
            "text": str(text).strip(),
            "confidence": float(confidence),
            "bbox": bbox,
            "method": method_name
        })

    return detections


def perform_ocr(processed_image):
    return detections_from_reader(
        processed_image,
        "OCR"
    )


# ==========================================================
# IFSC REGION DETECTION AND CROPPING
# ==========================================================

def get_bbox_coordinates(item):
    try:
        bbox = item.get("bbox")

        if bbox is None:
            return None

        points = [
            (float(point[0]), float(point[1]))
            for point in bbox
        ]

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]

        return (
            min(xs),
            min(ys),
            max(xs),
            max(ys)
        )

    except (TypeError, ValueError, IndexError):
        return None


def is_ifsc_label_detection(text):
    return bool(
        re.search(
            r"\bIFSC(?:\s+CODE)?\b",
            str(text or ""),
            re.IGNORECASE
        )
    )


def find_ifsc_region(detections, image_width, image_height):
    """
    Find the OCR bounding box containing the IFSC label.

    The crop includes the IFSC label and nearby code, but
    avoids expanding far enough to include the MICR field.
    """

    candidates = []

    for item in detections:
        if not is_ifsc_label_detection(item.get("text", "")):
            continue

        coordinates = get_bbox_coordinates(item)

        if coordinates is None:
            continue

        x1, y1, x2, y2 = coordinates

        candidates.append({
            "box": (x1, y1, x2, y2),
            "confidence": float(item.get("confidence", 0))
        })

    if not candidates:
        return None

    best = max(
        candidates,
        key=lambda item: item["confidence"]
    )

    x1, y1, x2, y2 = best["box"]

    # Include space before and after the label.
    # The right padding is intentionally limited so
    # the neighbouring HICR/MICR area is excluded.
    left = max(0, int(x1 - 35))
    top = max(0, int(y1 - 22))
    right = min(image_width, int(x2 + 105))
    bottom = min(image_height, int(y2 + 24))

    if right <= left or bottom <= top:
        return None

    return left, top, right, bottom


def prepare_ifsc_crop(crop):
    """
    Enlarge and enhance the IFSC region for OCR.
    """

    if crop is None or crop.size == 0:
        return None

    enlarged = cv2.resize(
        crop,
        None,
        fx=2.5,
        fy=2.5,
        interpolation=cv2.INTER_CUBIC
    )

    if len(enlarged.shape) == 3:
        gray = cv2.cvtColor(
            enlarged,
            cv2.COLOR_RGB2GRAY
        )
    else:
        gray = enlarged.copy()

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(4, 4)
    )

    enhanced = clahe.apply(gray)

    sharpen_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    sharpened = cv2.filter2D(
        enhanced,
        -1,
        sharpen_kernel
    )

    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        9
    )

    return {
        "IFSC Crop Enhanced": enhanced,
        "IFSC Crop Sharpened": sharpened,
        "IFSC Crop Adaptive": adaptive
    }


def perform_ifsc_crop_ocr(variants, method_results):
    """
    Run additional OCR on the IFSC region.

    The crop is located separately for each existing
    preprocessing method. Crop detections are translated
    back into full-image coordinates.
    """

    extra_detections = []

    for method_name, variant in variants.items():
        original_detections = method_results.get(
            method_name, {}
        ).get("detections", [])

        height, width = variant.shape[:2]

        region = find_ifsc_region(
            original_detections,
            width,
            height
        )

        if region is None:
            continue

        left, top, right, bottom = region

        crop = variant[top:bottom, left:right]

        crop_variants = prepare_ifsc_crop(crop)

        if not crop_variants:
            continue

        for crop_method, crop_image in crop_variants.items():
            try:
                crop_results = detections_from_reader(
                    crop_image,
                    crop_method
                )

                for item in crop_results:
                    translated = dict(item)

                    translated["method"] = crop_method

                    # Translate crop coordinates back to
                    # the original full-image coordinate space.
                    translated_bbox = []

                    for point in item["bbox"]:
                        translated_bbox.append([
                            float(point[0]) / 2.5 + left,
                            float(point[1]) / 2.5 + top
                        ])

                    translated["bbox"] = translated_bbox

                    extra_detections.append(translated)

            except Exception:
                # A failed crop OCR attempt must not stop
                # the normal cheque extraction pipeline.
                continue

    return extra_detections


# ==========================================================
# OCR QUALITY AND MULTI-METHOD OCR
# ==========================================================

def calculate_ocr_quality(detections):
    if not detections:
        return 0

    average = sum(
        item["confidence"] for item in detections
    ) / len(detections)

    text = " ".join(
        item["text"] for item in detections
    ).upper()

    keywords = [
        "BANK", "CHEQUE", "DATE",
        "PAY", "AMOUNT", "RUPEES",
        "IFSC", "MICR"
    ]

    keyword_score = sum(
        1 for word in keywords if word in text
    )

    useful_blocks = sum(
        1 for item in detections
        if len(item["text"].strip()) >= 2
    )

    return (
        average
        + keyword_score * 2
        + min(useful_blocks, 20) * 0.3
    )


def perform_multi_ocr(image):
    variants = create_preprocessing_variants(image)
    method_results = {}

    for method_name, variant in variants.items():
        detections = perform_ocr(variant)

        for item in detections:
            item["method"] = method_name

        method_results[method_name] = {
            "detections": detections,
            "quality": calculate_ocr_quality(detections)
        }

    if not method_results:
        return "", [], {}

    # Run additional OCR only on the IFSC region.
    crop_detections = perform_ifsc_crop_ocr(
        variants,
        method_results
    )

    # Store crop detections separately so they can be
    # included in extraction and confidence calculations.
    method_results["IFSC Region OCR"] = {
        "detections": crop_detections,
        "quality": calculate_ocr_quality(crop_detections)
    }

    best_method = max(
        (
            name for name in method_results
            if name != "IFSC Region OCR"
        ),
        key=lambda key: method_results[key]["quality"]
    )

    best_detections = method_results[
        best_method
    ]["detections"]

    raw_text = "\n".join(
        item["text"] for item in best_detections
    )

    return raw_text, best_detections, method_results


def collect_all_detections(method_results):
    all_detections = []

    for method_name, result in method_results.items():
        for item in result["detections"]:
            detection = dict(item)
            detection["method"] = (
                item.get("method", method_name)
            )
            all_detections.append(detection)

    return all_detections


# ==========================================================
# GENERAL HELPERS
# ==========================================================

def clean_text(value):
    return re.sub(
        r"\s+", " ", str(value or "")
    ).strip()


def normalize_numeric(value):
    return re.sub(r"[^0-9]", "", str(value))


def normalize_alphanumeric(value):
    return re.sub(
        r"[^A-Z0-9]", "", str(value).upper()
    )


def get_lines(raw_text):
    return [
        clean_text(line)
        for line in raw_text.splitlines()
        if clean_text(line)
    ]


# ==========================================================
# CHEQUE NUMBER
# ==========================================================

def extract_cheque_number(raw_text, detections=None):
    candidates = []

    patterns = [
        r"CHEQUE\s*(?:NO|NUMBER|#)?\s*[:.]?\s*([0-9OQILSBZ]{5,8})",
        r"CHQ\s*(?:NO|NUMBER|#)?\s*[:.]?\s*([0-9OQILSBZ]{5,8})"
    ]

    sources = [raw_text]

    if detections:
        sources.extend(item["text"] for item in detections)

    corrections = str.maketrans({
        "O": "0", "Q": "0", "I": "1",
        "L": "1", "S": "5", "B": "8", "Z": "2"
    })

    for source in sources:
        for pattern in patterns:
            for match in re.findall(
                pattern, source, re.IGNORECASE
            ):
                value = match.upper().translate(corrections)

                if value.isdigit() and 5 <= len(value) <= 8:
                    candidates.append(value)

    if not candidates:
        return ""

    return Counter(candidates).most_common(1)[0][0]


# ==========================================================
# DATE
# ==========================================================

def extract_date(raw_text):
    patterns = [
        r"\b\d{2}[/-]\d{2}[/-]\d{4}\b",
        r"\b\d{2}\.\d{2}\.\d{4}\b",
        r"\b\d{4}[/-]\d{2}[/-]\d{2}\b"
    ]

    for pattern in patterns:
        match = re.search(pattern, raw_text)

        if match:
            return match.group(0)

    return ""


# ==========================================================
# PAYEE
# ==========================================================

def is_date_line(value):
    return bool(
        re.search(r"\d{2}[/-]\d{2}[/-]\d{4}", value)
    )


def clean_payee_candidate(value):
    value = clean_text(value)
    value = re.sub(r"[^A-Za-z .'-]", "", value)
    value = clean_text(value)

    if not value or len(value) > 60:
        return ""

    blocked = [
        "SPECIMEN", "NOT NEGOTIABLE", "NOT NEGOT",
        "AMOUNT", "DATE", "CHEQUE", "BANK",
        "IFSC", "MICR", "HYDERABAD", "CHENNAI",
        "BENGALURU", "SAMPLE", "PRACTICE",
        "CENTRE", "CENTER", "PRODUCE", "ACCOUNT",
        "RUPEES", "INR", "AUTHORIZED", "SIGNATORY"
    ]

    upper = value.upper()

    if any(word in upper for word in blocked):
        return ""

    words = value.split()

    if not 2 <= len(words) <= 4:
        return ""

    if not all(
        re.fullmatch(r"[A-Za-z][A-Za-z'-]*", word)
        for word in words
    ):
        return ""

    return value


def extract_payee(raw_text, detections=None):
    lines = get_lines(raw_text)
    label_index = None

    for index, line in enumerate(lines):
        upper = line.upper()

        if (
            "PAYEE" in upper
            or (
                "PAY" in upper
                and ("TO" in upper or "ORDER" in upper)
            )
            or re.fullmatch(r"PAY\s*:?", upper)
        ):
            label_index = index
            break

    if label_index is None:
        return ""

    for line in lines[label_index + 1:label_index + 7]:
        upper = line.upper()

        if any(
            word in upper
            for word in [
                "AMOUNT", "IFSC", "MICR", "HICR",
                "RUPEES", "INR", "AUTHORIZED"
            ]
        ):
            break

        if is_date_line(line):
            continue

        candidate = clean_payee_candidate(line)

        if candidate:
            return candidate

    return ""


# ==========================================================
# NUMERIC AMOUNT
# ==========================================================

def format_amount(value):
    try:
        number = Decimal(str(value).replace(",", ""))

        if number <= 0:
            return ""

        return f"{number:.2f}".rstrip("0").rstrip(".")

    except (InvalidOperation, ValueError, TypeError):
        return ""


def extract_amount_from_line(line):
    patterns = [
        r"(?:INR|RS\.?|RUPEES)\s*[:.]?\s*([0-9,]+(?:\.\d{1,2})?)",
        r"(?<![A-Za-z0-9])([0-9]{1,3}(?:,[0-9]{2,3})+(?:\.\d{1,2})?)(?![A-Za-z0-9])",
        r"(?<![A-Za-z0-9])([0-9]{4,}(?:\.\d{1,2})?)(?![A-Za-z0-9])"
    ]

    for pattern in patterns:
        matches = re.findall(pattern, line, re.IGNORECASE)

        for value in matches:
            formatted = format_amount(value)

            if formatted:
                return formatted

    return ""


def extract_numeric_amount(raw_text):
    lines = get_lines(raw_text)

    for line in lines:
        upper = line.upper()

        if is_date_line(line):
            continue

        if re.search(r"\b(?:INR|RS\.?|RUPEES)\b", upper):
            amount = extract_amount_from_line(line)

            if amount:
                return amount

    label_indexes = []

    for index, line in enumerate(lines):
        upper = line.upper()

        if "AMOUNT" in upper or "RUPEES" in upper:
            label_indexes.append(index)

    for label_index in label_indexes:
        for line in lines[label_index:label_index + 5]:
            upper = line.upper()

            if any(
                marker in upper
                for marker in [
                    "IFSC", "MICR", "HICR",
                    "CHEQUE", "SIGNATURE"
                ]
            ):
                break

            if is_date_line(line):
                continue

            amount = extract_amount_from_line(line)

            if amount:
                return amount

    for line in lines:
        upper = line.upper()

        if is_date_line(line):
            continue

        if any(
            marker in upper
            for marker in [
                "CHEQUE", "MICR", "HICR",
                "IFSC", "ACCOUNT", "A/C"
            ]
        ):
            continue

        if re.search(r"[A-Za-z]{4,}", line):
            continue

        amount = extract_amount_from_line(line)

        if amount:
            return amount

    return ""


# ==========================================================
# AMOUNT IN WORDS
# ==========================================================

def correct_amount_word_ocr(value):
    corrections = {
        "TXELVE": "TWELVE",
        "TWEIVE": "TWELVE",
        "TWEI VE": "TWELVE",
        "TH0USAND": "THOUSAND",
        "F0UR": "FOUR",
        "HUNDRED0": "HUNDRED"
    }

    return " ".join(
        corrections.get(word.upper(), word.upper())
        for word in value.split()
    )


NUMBER_WORDS = {
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE",
    "SIX", "SEVEN", "EIGHT", "NINE", "TEN",
    "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN",
    "FIFTEEN", "SIXTEEN", "SEVENTEEN", "EIGHTEEN",
    "NINETEEN", "TWENTY", "THIRTY", "FORTY",
    "FIFTY", "SIXTY", "SEVENTY", "EIGHTY",
    "NINETY", "HUNDRED", "THOUSAND", "LAKH",
    "LAKHS", "LAC", "LACS", "CRORE", "CRORES",
    "ONLY"
}


def looks_like_amount_words(line):
    words = re.findall(r"[A-Z]+", line.upper())

    if not words:
        return False

    meaningful = [
        word for word in words
        if word not in {"AND", "ONLY"}
    ]

    recognized = sum(
        1 for word in meaningful
        if word in NUMBER_WORDS
    )

    return (
        len(meaningful) >= 2
        and recognized >= 2
        and (
            "ONLY" in words
            or recognized >= 3
        )
    )


def extract_amount_words(raw_text):
    lines = get_lines(raw_text)
    label_index = None

    for index, line in enumerate(lines):
        upper = line.upper()

        if "AMOUNT" in upper and "WORD" in upper:
            label_index = index
            break

    if label_index is not None:
        collected = []

        for line in lines[label_index + 1:]:
            upper = line.upper()

            if any(
                marker in upper
                for marker in [
                    "IFSC", "MICR", "HICR",
                    "A/C", "ACCOUNT", "SIGNATURE",
                    "AUTHORIZED"
                ]
            ):
                break

            if re.fullmatch(r"[\d,.\s]+", line):
                continue

            if looks_like_amount_words(line):
                cleaned = re.sub(
                    r"[^A-Za-z ]", " ", line
                )
                collected.append(clean_text(cleaned))

                if "ONLY" in upper:
                    break

        if collected:
            return correct_amount_word_ocr(
                " ".join(collected).upper()
            )

    for line in lines:
        upper = line.upper()

        if looks_like_amount_words(upper):
            cleaned = re.sub(
                r"[^A-Za-z ]", " ", line
            )

            cleaned = clean_text(cleaned)

            if cleaned:
                return correct_amount_word_ocr(
                    cleaned.upper()
                )

    return ""


# ==========================================================
# IFSC
# ==========================================================

def correct_ifsc_characters(value):
    value = normalize_alphanumeric(value)

    if len(value) != 11:
        return ""

    first_four = value[:4].translate(str.maketrans({
        "0": "O",
        "1": "I",
        "5": "S",
        "8": "B"
    }))

    fifth = value[4].translate(str.maketrans({
        "O": "0",
        "Q": "0"
    }))

    last_six = value[5:].translate(str.maketrans({
        "O": "0",
        "Q": "0",
        "S": "5",
        "I": "1",
        "L": "1",
        "B": "8",
        "Z": "2"
    }))

    candidate = first_four + fifth + last_six

    if re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", candidate):
        return candidate

    return ""


def classify_ifsc_candidate(value):
    compact = normalize_alphanumeric(value)

    if len(compact) != 11:
        return None

    if re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", compact):
        return compact, "exact"

    corrected = correct_ifsc_characters(compact)

    if corrected:
        return corrected, "corrected"

    return None


def extract_ifsc_code_after_label(text):
    if not text:
        return []

    lines = get_lines(str(text))
    results = []

    for index, line in enumerate(lines):
        match = re.search(
            r"IFSC(?:\s+CODE)?\s*[:.]?\s*(.*)",
            line,
            re.IGNORECASE
        )

        if not match:
            continue

        code_text = match.group(1)

        if len(normalize_alphanumeric(code_text)) < 11:
            if index + 1 < len(lines):
                next_line = lines[index + 1]

                if re.search(
                    r"\b(?:MICR|HICR|DATE|CHEQUE|AMOUNT|RUPEES|A/C|ACCOUNT)\b",
                    next_line,
                    re.IGNORECASE
                ):
                    continue

                code_text = next_line

        code_text = re.split(
            r"\b(?:MICR|HICR|CHEQUE|DATE|AMOUNT|RUPEES|A/C|ACCOUNT)\b",
            code_text,
            maxsplit=1,
            flags=re.IGNORECASE
        )[0]

        compact = normalize_alphanumeric(code_text)

        if len(compact) < 11:
            continue

        result = classify_ifsc_candidate(compact[:11])

        if result:
            results.append(result)

    return results


def get_detection_y_position(item):
    try:
        bbox = item.get("bbox")

        if bbox is None:
            return None

        y_values = [
            float(point[1]) for point in bbox
        ]

        return sum(y_values) / len(y_values)

    except (TypeError, ValueError, IndexError):
        return None


def detections_are_same_line(first, second):
    try:
        first_bbox = first.get("bbox")
        second_bbox = second.get("bbox")

        if first_bbox is None or second_bbox is None:
            return False

        first_y = [float(point[1]) for point in first_bbox]
        second_y = [float(point[1]) for point in second_bbox]

        first_center = sum(first_y) / len(first_y)
        second_center = sum(second_y) / len(second_y)

        first_height = max(first_y) - min(first_y)
        second_height = max(second_y) - min(second_y)

        allowed_gap = max(
            25,
            (first_height + second_height) * 0.8
        )

        return abs(first_center - second_center) <= allowed_gap

    except (TypeError, ValueError, IndexError):
        return False


def get_labelled_ifsc_from_detections(detections):
    results = []
    by_method = {}

    for item in detections or []:
        method = item.get("method", "OCR")
        by_method.setdefault(method, []).append(item)

    for method, items in by_method.items():
        for index, item in enumerate(items):
            text = item.get("text", "")

            labelled = extract_ifsc_code_after_label(text)

            for value, match_type in labelled:
                results.append({
                    "value": value,
                    "match_type": match_type,
                    "confidence": float(item.get("confidence", 0)),
                    "method": method
                })

            if re.search(r"\bIFSC\b", text, re.IGNORECASE):
                if labelled:
                    continue

                if index + 1 >= len(items):
                    continue

                next_item = items[index + 1]
                next_text = next_item.get("text", "")

                if not detections_are_same_line(item, next_item):
                    continue

                if re.search(
                    r"\b(?:MICR|HICR|DATE|CHEQUE|AMOUNT|RUPEES)\b",
                    next_text,
                    re.IGNORECASE
                ):
                    continue

                candidate = classify_ifsc_candidate(next_text)

                if candidate:
                    value, match_type = candidate

                    results.append({
                        "value": value,
                        "match_type": match_type,
                        "confidence": (
                            float(item.get("confidence", 0))
                            + float(next_item.get("confidence", 0))
                        ) / 2,
                        "method": method
                    })

    return results


def extract_ifsc(raw_text, detections=None):
    candidates = []

    for value, match_type in extract_ifsc_code_after_label(raw_text):
        candidates.append({
            "value": value,
            "match_type": match_type,
            "confidence": 0.0
        })

    for item in get_labelled_ifsc_from_detections(detections or []):
        candidates.append(item)

    if not candidates:
        return ""

    candidates.sort(
        key=lambda item: (
            item["match_type"] == "exact",
            item["confidence"]
        ),
        reverse=True
    )

    return candidates[0]["value"]


# ==========================================================
# MICR
# ==========================================================

def is_micr_label(value):
    normalized = normalize_alphanumeric(value)

    return bool(
        re.search(r"(?:MICR|HICR|M1CR|H1CR)", normalized)
    )


def normalize_micr_candidate(value):
    value = normalize_alphanumeric(value)

    corrections = str.maketrans({
        "O": "0", "Q": "0", "D": "0",
        "I": "1", "L": "1",
        "Z": "2", "S": "5", "B": "8"
    })

    corrected = value.translate(corrections)

    if len(corrected) == 9 and corrected.isdigit():
        return corrected

    if len(corrected) > 9:
        for start in range(len(corrected) - 8):
            candidate = corrected[start:start + 9]

            if candidate.isdigit():
                return candidate

    return ""


def extract_micr(raw_text, detections=None):
    lines = get_lines(raw_text)

    for index, line in enumerate(lines):
        if not is_micr_label(line):
            continue

        for candidate_line in lines[index:index + 4]:
            if candidate_line != line and any(
                marker in candidate_line.upper()
                for marker in [
                    "IFSC", "CHEQUE", "AMOUNT", "SIGNATURE"
                ]
            ):
                break

            candidate = normalize_micr_candidate(candidate_line)

            if candidate:
                return candidate

    if detections:
        for index, item in enumerate(detections):
            if not is_micr_label(item.get("text", "")):
                continue

            for next_index in range(
                index, min(index + 4, len(detections))
            ):
                candidate = normalize_micr_candidate(
                    detections[next_index].get("text", "")
                )

                if candidate:
                    return candidate

    return ""


# ==========================================================
# BANK NAME
# ==========================================================

def clean_bank_candidate(value):
    value = clean_text(value)

    value = re.sub(
        r"[^A-Za-z0-9 &.'-]", " ", value
    )

    value = clean_text(value)

    if not value or len(value) > 70:
        return ""

    upper = value.upper()

    blocked = [
        "SPECIMEN", "NOT NEGOTIABLE", "CHEQUE",
        "DATE", "PAY TO", "AMOUNT", "IFSC",
        "MICR", "HICR", "HYDERABAD", "CHENNAI",
        "SAMPLE", "PRACTICE CENTRE",
        "PRACTICE CENTER", "SIGNATURE",
        "BENGALURU"
    ]

    if any(item in upper for item in blocked):
        return ""

    if not re.search(r"[A-Z]", upper):
        return ""

    return value


def bank_candidate_score(value, confidence=0.0, y_position=None):
    upper = value.upper()
    words = upper.split()

    score = float(confidence) * 10

    if "BANK" in words:
        score += 30

    if len(words) >= 2:
        score += 12

    if len(words) >= 3:
        score += 5

    if len(value) > 8:
        score += 5

    if upper == "BANK":
        score -= 25

    if y_position is not None:
        if y_position < 0.35:
            score += 8
        elif y_position > 0.75:
            score -= 12

    return score


def extract_bank_name(raw_text, detections=None):
    candidates = []

    for line in get_lines(raw_text)[:12]:
        cleaned = clean_bank_candidate(line)

        if cleaned and "BANK" in cleaned.upper().split():
            candidates.append({
                "text": cleaned,
                "confidence": 0.0,
                "y": None
            })

    if detections:
        grouped = {}

        for item in detections:
            method = item.get("method", "OCR")
            grouped.setdefault(method, []).append(item)

        for method, items in grouped.items():
            for index, item in enumerate(items):
                current = clean_bank_candidate(
                    item.get("text", "")
                )

                if current and "BANK" in current.upper().split():
                    candidates.append({
                        "text": current,
                        "confidence": float(item.get("confidence", 0)),
                        "y": get_detection_y_position(item)
                    })

                for count in (2, 3):
                    group = items[index:index + count]

                    if len(group) != count:
                        continue

                    combined = clean_text(
                        " ".join(
                            part.get("text", "")
                            for part in group
                        )
                    )

                    cleaned = clean_bank_candidate(combined)

                    if (
                        not cleaned
                        or "BANK" not in cleaned.upper().split()
                    ):
                        continue

                    confidence = sum(
                        float(part.get("confidence", 0))
                        for part in group
                    ) / len(group)

                    y_values = [
                        get_detection_y_position(part)
                        for part in group
                    ]

                    y_values = [
                        value for value in y_values
                        if value is not None
                    ]

                    y_position = (
                        sum(y_values) / len(y_values)
                        if y_values else None
                    )

                    candidates.append({
                        "text": cleaned,
                        "confidence": confidence,
                        "y": y_position
                    })

    if not candidates:
        return ""

    unique = {}

    for candidate in candidates:
        key = normalize_alphanumeric(candidate["text"])

        score = bank_candidate_score(
            candidate["text"],
            candidate["confidence"],
            candidate["y"]
        )

        if key not in unique or score > unique[key]["score"]:
            unique[key] = {
                "text": candidate["text"],
                "score": score
            }

    ranked = sorted(
        unique.values(),
        key=lambda item: item["score"],
        reverse=True
    )

    for candidate in ranked:
        if len(candidate["text"].split()) >= 2:
            return candidate["text"]

    return ranked[0]["text"]


# ==========================================================
# EXTRACT ALL FIELDS
# ==========================================================

def extract_candidates(raw_text, detections=None):
    return {
        "bank_name": extract_bank_name(
            raw_text, detections
        ),
        "cheque_number": extract_cheque_number(
            raw_text, detections
        ),
        "date": extract_date(raw_text),
        "payee": extract_payee(
            raw_text, detections
        ),
        "amount_numeric": extract_numeric_amount(
            raw_text
        ),
        "amount_words": extract_amount_words(
            raw_text
        ),
        "ifsc": extract_ifsc(
            raw_text, detections
        ),
        "micr": extract_micr(
            raw_text, detections
        )
    }


# ==========================================================
# CONFIDENCE NORMALIZATION
# ==========================================================

def normalize_confidence_text(value, numeric=False):
    value = str(value or "").upper()

    if numeric:
        return normalize_numeric(value)

    return re.sub(
        r"[^A-Z0-9]+", " ", value
    ).strip()


def tokens_match(expected, detected, allow_fuzzy=True):
    if expected == detected:
        return True

    if not allow_fuzzy:
        return False

    if len(expected) < 4 or len(detected) < 4:
        return False

    if expected.isdigit() or detected.isdigit():
        return False

    similarity = SequenceMatcher(
        None, expected, detected
    ).ratio()

    return similarity >= 0.90


# ==========================================================
# MONETARY VALUE CONFIDENCE MATCHING
# ==========================================================

def parse_money_value(value, require_currency_context=False):
    text = str(value or "").upper().strip()

    if not text:
        return None

    has_currency = bool(
        re.search(r"\b(?:INR|RS\.?|RUPEES)\b", text)
    )

    amount_pattern = (
        r"(?<![A-Z0-9])"
        r"([0-9]{1,3}(?:,[0-9]{2,3})+(?:\.[0-9]{1,2})?"
        r"|[0-9]+(?:\.[0-9]{1,2})?)"
        r"(?![A-Z0-9])"
    )

    matches = re.findall(amount_pattern, text)

    if not matches:
        return None

    if require_currency_context:
        has_formatted_amount = any(
            "," in item or "." in item
            for item in matches
        )

        if not has_currency and not has_formatted_amount:
            return None

    try:
        return Decimal(matches[-1].replace(",", "")).quantize(
            Decimal("0.01")
        )

    except (InvalidOperation, ValueError):
        return None


def get_amount_method_scores(field_value, detections):
    expected = parse_money_value(field_value)

    if expected is None:
        return {}

    method_scores = {}

    for item in detections:
        detected_text = item.get("text", "")

        detected_value = parse_money_value(
            detected_text,
            require_currency_context=True
        )

        if detected_value is None:
            continue

        if detected_value == expected:
            method = item.get("method", "OCR")

            method_scores[method] = max(
                method_scores.get(method, 0.0),
                float(item.get("confidence", 0.0))
            )

    return method_scores


# ==========================================================
# DETECTION SEQUENCES
# ==========================================================

def get_detection_text_sequences(detections):
    by_method = {}

    for item in detections:
        method = item.get("method", "OCR")
        by_method.setdefault(method, []).append(item)

    sequences = []

    for method, items in by_method.items():
        for item in items:
            sequences.append({
                "method": method,
                "text": item.get("text", ""),
                "confidence": float(
                    item.get("confidence", 0.0)
                )
            })

        for index in range(len(items) - 1):
            first = items[index]
            second = items[index + 1]

            sequences.append({
                "method": method,
                "text": (
                    str(first.get("text", "")) + " " +
                    str(second.get("text", ""))
                ),
                "confidence": (
                    float(first.get("confidence", 0.0)) +
                    float(second.get("confidence", 0.0))
                ) / 2
            })

    return sequences


# ==========================================================
# IFSC AND MICR CONFIDENCE MATCHING
# ==========================================================

def get_ifsc_confidence_matches(field_value, detections):
    exact_scores = {}
    corrected_scores = {}

    for item in get_labelled_ifsc_from_detections(detections):
        if item["value"] != field_value:
            continue

        method = item["method"]
        confidence = item["confidence"]

        target = (
            exact_scores
            if item["match_type"] == "exact"
            else corrected_scores
        )

        target[method] = max(
            target.get(method, 0.0),
            confidence
        )

    return {
        "exact": exact_scores,
        "corrected": corrected_scores
    }


def get_micr_confidence_matches(field_value, detections):
    exact_scores = {}
    corrected_scores = {}

    for sequence in get_detection_text_sequences(detections):
        method = sequence["method"]
        raw = normalize_alphanumeric(sequence["text"])

        if len(raw) < 9:
            continue

        for start in range(len(raw) - 8):
            candidate_text = raw[start:start + 9]

            if candidate_text == field_value:
                exact_scores[method] = max(
                    exact_scores.get(method, 0.0),
                    sequence["confidence"]
                )
                continue

            corrected = normalize_micr_candidate(
                candidate_text
            )

            if corrected == field_value:
                corrected_scores[method] = max(
                    corrected_scores.get(method, 0.0),
                    sequence["confidence"]
                )

    for method in exact_scores:
        corrected_scores.pop(method, None)

    return {
        "exact": exact_scores,
        "corrected": corrected_scores
    }


def summarize_code_evidence(matches, code_name):
    exact_scores = matches["exact"]
    corrected_scores = matches["corrected"]

    combined_scores = dict(corrected_scores)
    combined_scores.update(exact_scores)

    if not combined_scores:
        return {
            "confidence": None,
            "coverage": 0.0,
            "matched_tokens": 0,
            "total_tokens": 1,
            "methods_supporting": 0,
            "exact_methods": 0,
            "corrected_methods": 0,
            "evidence_type": "none",
            "status": f"No matching {code_name} OCR evidence"
        }

    average = (
        sum(combined_scores.values())
        / len(combined_scores)
    )

    exact_count = len(exact_scores)
    corrected_count = len(corrected_scores)

    if exact_count and corrected_count:
        evidence_type = "mixed"
        status = (
            f"Exact OCR evidence in {exact_count} method(s); "
            f"OCR-corrected evidence in {corrected_count} method(s)"
        )
    elif exact_count:
        evidence_type = "exact"
        status = f"Exact {code_name} OCR evidence found"
    else:
        evidence_type = "corrected"
        status = (
            f"{code_name} matched only after OCR character correction; "
            "manual verification recommended"
        )

    return {
        "confidence": round(average * 100, 2),
        "coverage": 100.0,
        "matched_tokens": 1,
        "total_tokens": 1,
        "methods_supporting": len(combined_scores),
        "exact_methods": exact_count,
        "corrected_methods": corrected_count,
        "evidence_type": evidence_type,
        "status": status
    }


# ==========================================================
# TOKEN CONFIDENCE
# ==========================================================

def get_token_method_scores(token, detections, numeric=False):
    method_scores = {}

    for item in detections:
        detected = normalize_confidence_text(
            item["text"],
            numeric=numeric
        )

        detected_tokens = re.findall(
            r"[A-Z0-9]+", detected
        )

        matched = any(
            tokens_match(
                token,
                detected_token,
                allow_fuzzy=not numeric
            )
            for detected_token in detected_tokens
        )

        if matched:
            method = item.get("method", "OCR")

            method_scores[method] = max(
                method_scores.get(method, 0.0),
                float(item["confidence"])
            )

    return method_scores


# ==========================================================
# FIELD-LEVEL OCR CONFIDENCE
# ==========================================================

def calculate_field_confidence(fields, detections):
    results = {}

    for field_name, field_value in fields.items():

        if not field_value:
            results[field_name] = {
                "confidence": None,
                "coverage": 0.0,
                "matched_tokens": 0,
                "total_tokens": 0,
                "methods_supporting": 0,
                "exact_methods": 0,
                "corrected_methods": 0,
                "evidence_type": "none",
                "status": "No extracted value"
            }
            continue

        if field_name == "ifsc":
            matches = get_ifsc_confidence_matches(
                field_value, detections
            )

            results[field_name] = summarize_code_evidence(
                matches, "IFSC"
            )
            continue

        if field_name == "micr":
            matches = get_micr_confidence_matches(
                field_value, detections
            )

            results[field_name] = summarize_code_evidence(
                matches, "MICR"
            )
            continue

        if field_name == "amount_numeric":
            method_scores = get_amount_method_scores(
                field_value, detections
            )

            if method_scores:
                average = (
                    sum(method_scores.values())
                    / len(method_scores)
                )

                results[field_name] = {
                    "confidence": round(average * 100, 2),
                    "coverage": 100.0,
                    "matched_tokens": 1,
                    "total_tokens": 1,
                    "methods_supporting": len(method_scores),
                    "exact_methods": len(method_scores),
                    "corrected_methods": 0,
                    "evidence_type": "exact",
                    "status": (
                        "Exact monetary OCR evidence found "
                        "using normalized amount comparison"
                    )
                }
            else:
                results[field_name] = {
                    "confidence": None,
                    "coverage": 0.0,
                    "matched_tokens": 0,
                    "total_tokens": 1,
                    "methods_supporting": 0,
                    "exact_methods": 0,
                    "corrected_methods": 0,
                    "evidence_type": "none",
                    "status": "No matching monetary OCR evidence"
                }

            continue

        numeric = field_name == "cheque_number"

        normalized_value = normalize_confidence_text(
            field_value,
            numeric=numeric
        )

        tokens = re.findall(
            r"[A-Z0-9]+", normalized_value
        )

        token_scores = []
        matched_tokens = 0
        supporting_methods = set()

        for token in tokens:
            method_scores = get_token_method_scores(
                token,
                detections,
                numeric=numeric
            )

            if method_scores:
                matched_tokens += 1

                token_scores.append(
                    sum(method_scores.values())
                    / len(method_scores)
                )

                supporting_methods.update(
                    method_scores.keys()
                )

        total_tokens = len(tokens)

        coverage = (
            matched_tokens / total_tokens * 100
            if total_tokens else 0
        )

        confidence = (
            sum(token_scores) / len(token_scores) * 100
            if token_scores else None
        )

        if matched_tokens == total_tokens:
            status = "OCR evidence found across available methods"
        elif matched_tokens > 0:
            status = "Partial OCR evidence – verify manually"
        else:
            status = "No matching OCR evidence"

        results[field_name] = {
            "confidence": (
                round(confidence, 2)
                if confidence is not None else None
            ),
            "coverage": round(coverage, 2),
            "matched_tokens": matched_tokens,
            "total_tokens": total_tokens,
            "methods_supporting": len(supporting_methods),
            "exact_methods": len(supporting_methods),
            "corrected_methods": 0,
            "evidence_type": (
                "exact" if matched_tokens else "none"
            ),
            "status": status
        }

    return results


# ==========================================================
# MAIN EXTRACTION FUNCTION
# ==========================================================

def extract_cheque(image):
    raw_text, detections, method_results = perform_multi_ocr(
        image
    )

    all_detections = collect_all_detections(
        method_results
    )

    fields = extract_candidates(
        raw_text,
        all_detections
    )

    field_confidence = calculate_field_confidence(
        fields,
        all_detections
    )

    return {
        "fields": fields,
        "raw_text": raw_text,
        "detections": detections,
        "field_confidence": field_confidence,
        "ocr_methods": {
            name: {
                "quality": round(result["quality"], 2),
                "detection_count": len(result["detections"])
            }
            for name, result in method_results.items()
        }
    }
