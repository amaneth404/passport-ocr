"""
OCR Engine for Passport / ID Card Recognition
Author: Amanuel Afwerki
Description:
    Preprocessing pipeline for degraded identity document images.
    Applies noise reduction, contrast enhancement, binarisation,
    and contour-based document extraction before OCR.
"""

import cv2
import numpy as np
import pytesseract
import re
import base64
from PIL import Image


# ── Preprocessing Pipeline ────────────────────────────────────────────────────

def preprocess_image(image_path):
    """
    Full preprocessing pipeline for degraded document images.
    Returns a dict of all intermediate stages for visualisation.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")

    stages = {}
    stages["original"] = img.copy()

    # 1. Resize for consistent processing
    h, w = img.shape[:2]
    scale = 1200 / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    stages["resized"] = img.copy()

    # 2. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    stages["grayscale"] = gray.copy()

    # 3. Noise reduction — bilateral filter preserves edges better than Gaussian
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    stages["denoised"] = denoised.copy()

    # 4. Contrast enhancement — CLAHE (handles uneven lighting)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    stages["contrast_enhanced"] = enhanced.copy()

    # 5. Adaptive binarisation — handles shadows and degradation
    binary = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=21,
        C=8
    )
    stages["binarised"] = binary.copy()

    # 6. Morphological cleanup — remove small noise dots
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    stages["cleaned"] = cleaned.copy()

    return stages


def extract_document_region(stages):
    """
    Contour-based document region extraction.
    Finds the largest rectangular contour (the document boundary).
    Returns cropped document or original if no clear boundary found.
    """
    img = stages["resized"]
    gray = stages["grayscale"]

    # Edge detection
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, None, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img, stages["cleaned"], False

    # Find largest contour by area
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    doc_contour = None
    for cnt in contours[:5]:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        area = cv2.contourArea(cnt)
        img_area = img.shape[0] * img.shape[1]

        # Accept if roughly rectangular and large enough
        if len(approx) == 4 and area > img_area * 0.2:
            doc_contour = approx
            break

    if doc_contour is not None:
        # Draw contour on a copy for visualisation
        contour_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(contour_vis, [doc_contour], -1, (0, 100, 200), 3)

        # Crop to bounding rect of contour
        x, y, w, h = cv2.boundingRect(doc_contour)
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(img.shape[1] - x, w + 2 * margin)
        h = min(img.shape[0] - y, h + 2 * margin)

        cropped_color = img[y:y+h, x:x+w]
        cropped_binary = stages["cleaned"][y:y+h, x:x+w]
        return cropped_color, cropped_binary, True

    return img, stages["cleaned"], False


# ── OCR Extraction ────────────────────────────────────────────────────────────

def run_ocr(binary_image):
    """Run Tesseract OCR on preprocessed binary image."""
    config = "--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/<> .-:"
    text = pytesseract.image_to_string(binary_image, config=config)
    return text


def extract_fields(raw_text):
    """
    Parse extracted OCR text into structured identity document fields.
    Uses regex patterns tuned for MRZ and common passport/ID layouts.
    """
    fields = {
        "full_text": raw_text,
        "name": None,
        "date_of_birth": None,
        "document_number": None,
        "expiry_date": None,
        "nationality": None,
        "mrz_lines": [],
        "confidence": "low"
    }

    lines = [l.strip() for l in raw_text.split("\n") if l.strip()]

    # MRZ detection (Machine Readable Zone — bottom 2 lines of passport)
    mrz_pattern = re.compile(r'^[A-Z0-9<]{30,}$')
    mrz_lines = [l for l in lines if mrz_pattern.match(l.replace(" ", ""))]
    fields["mrz_lines"] = mrz_lines

    if len(mrz_lines) >= 2:
        fields["confidence"] = "high"
        fields = _parse_mrz(mrz_lines, fields)
    else:
        fields["confidence"] = "medium"
        fields = _parse_visual_zone(lines, fields)

    return fields


def _parse_mrz(mrz_lines, fields):
    """Parse ICAO 9303 Machine Readable Zone format."""
    try:
        line1 = mrz_lines[0].replace(" ", "").ljust(44, "<")
        line2 = mrz_lines[1].replace(" ", "").ljust(44, "<") if len(mrz_lines) > 1 else ""

        # Document number (line2, chars 0-8)
        if line2:
            doc_num = line2[0:9].replace("<", "").strip()
            if doc_num:
                fields["document_number"] = doc_num

            # DOB (line2, chars 13-18): YYMMDD
            dob_raw = line2[13:19]
            if re.match(r'\d{6}', dob_raw):
                fields["date_of_birth"] = f"{dob_raw[4:6]}/{dob_raw[2:4]}/{dob_raw[0:2]}"

            # Expiry (line2, chars 19-24): YYMMDD
            exp_raw = line2[19:25]
            if re.match(r'\d{6}', exp_raw):
                fields["expiry_date"] = f"{exp_raw[4:6]}/{exp_raw[2:4]}/{exp_raw[0:2]}"

            # Nationality (line2, chars 10-12)
            nat = line2[10:13].replace("<", "").strip()
            if nat:
                fields["nationality"] = nat

        # Name from line1 (chars 5 onwards, separated by <<)
        name_section = line1[5:].split("<<")
        if len(name_section) >= 2:
            surname = name_section[0].replace("<", " ").strip()
            given = name_section[1].replace("<", " ").strip()
            fields["name"] = f"{given} {surname}".strip()
        elif name_section:
            fields["name"] = name_section[0].replace("<", " ").strip()

    except Exception:
        pass

    return fields


def _parse_visual_zone(lines, fields):
    """Fallback: parse visual inspection zone using keyword patterns."""
    date_pattern = re.compile(r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{2}\s\w+\s\d{4})\b')
    doc_num_pattern = re.compile(r'\b([A-Z]{1,2}\d{6,9}|\d{8,9})\b')

    name_keywords = ["surname", "last name", "given name", "first name", "name"]
    dob_keywords = ["date of birth", "birth", "dob", "born"]
    exp_keywords = ["expiry", "expiration", "valid until", "date of expiry"]

    for i, line in enumerate(lines):
        line_lower = line.lower()

        # Name detection
        if any(kw in line_lower for kw in name_keywords) and not fields["name"]:
            parts = line.split(":")
            if len(parts) > 1 and parts[1].strip():
                fields["name"] = parts[1].strip()
            elif i + 1 < len(lines):
                fields["name"] = lines[i + 1]

        # DOB detection
        if any(kw in line_lower for kw in dob_keywords) and not fields["date_of_birth"]:
            match = date_pattern.search(line)
            if match:
                fields["date_of_birth"] = match.group()
            elif i + 1 < len(lines):
                match = date_pattern.search(lines[i + 1])
                if match:
                    fields["date_of_birth"] = match.group()

        # Expiry detection
        if any(kw in line_lower for kw in exp_keywords) and not fields["expiry_date"]:
            match = date_pattern.search(line)
            if match:
                fields["expiry_date"] = match.group()

        # Document number
        if not fields["document_number"]:
            match = doc_num_pattern.search(line)
            if match:
                fields["document_number"] = match.group()

    return fields


# ── Utility ───────────────────────────────────────────────────────────────────

def image_to_base64(img_array, is_gray=False):
    """Convert numpy image array to base64 string for HTML embedding."""
    if is_gray:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
    _, buffer = cv2.imencode(".jpg", img_array, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode("utf-8")


def process_document(image_path):
    """
    Full pipeline: preprocess → extract region → OCR → parse fields.
    Returns structured result dict for the web interface.
    """
    # Preprocessing
    stages = preprocess_image(image_path)

    # Document region extraction
    doc_color, doc_binary, region_found = extract_document_region(stages)

    # OCR
    raw_text = run_ocr(doc_binary)

    # Field parsing
    fields = extract_fields(raw_text)

    # Prepare stage images for visualisation
    stage_images = {
        "original":  image_to_base64(stages["original"]),
        "grayscale": image_to_base64(stages["grayscale"], is_gray=True),
        "enhanced":  image_to_base64(stages["contrast_enhanced"], is_gray=True),
        "binarised": image_to_base64(stages["binarised"], is_gray=True),
        "extracted": image_to_base64(doc_color),
    }

    return {
        "fields": fields,
        "stage_images": stage_images,
        "region_detected": region_found,
        "raw_text": raw_text,
    }
