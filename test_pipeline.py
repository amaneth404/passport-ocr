"""
Test script for the OCR preprocessing pipeline.
Generates a synthetic degraded passport-like image and runs the full pipeline.
Author: Amanuel Afwerki
"""

import cv2
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.ocr_engine import preprocess_image, extract_document_region, run_ocr, extract_fields


def create_synthetic_id(output_path):
    """
    Generate a synthetic degraded ID-like image for pipeline testing.
    Simulates worn, low-contrast document scan conditions.
    """
    # Base canvas — off-white like a worn document
    img = np.ones((400, 640, 3), dtype=np.uint8) * 235

    # Document border
    cv2.rectangle(img, (20, 20), (620, 380), (180, 175, 160), 2)

    # Header bar
    cv2.rectangle(img, (20, 20), (620, 70), (70, 100, 160), -1)
    cv2.putText(img, "FEDERAL DEMOCRATIC REPUBLIC", (40, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(img, "PASSPORT", (220, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    # Photo placeholder
    cv2.rectangle(img, (40, 90), (160, 210), (200, 195, 185), -1)
    cv2.rectangle(img, (40, 90), (160, 210), (160, 155, 145), 2)
    cv2.putText(img, "PHOTO", (72, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 135, 125), 1)

    # Fields
    fields = [
        ("Surname:", "AFWERKI"),
        ("Given Names:", "AMANUEL MULUGETA"),
        ("Nationality:", "ETH"),
        ("Date of Birth:", "15/03/1998"),
        ("Sex:", "M"),
        ("Date of Expiry:", "14/03/2031"),
        ("Document No:", "EP1234567"),
    ]

    y = 100
    for label, value in fields:
        cv2.putText(img, label, (180, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 95, 85), 1)
        cv2.putText(img, value, (310, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1)
        y += 30

    # MRZ zone
    cv2.rectangle(img, (20, 300), (620, 380), (245, 242, 235), -1)
    cv2.line(img, (20, 302), (620, 302), (160, 155, 145), 1)
    cv2.putText(img, "P<ETHAFWERKI<<AMANUEL<MULUGETA<<<<<<<<<<<<<<<",
                (28, 328), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1)
    cv2.putText(img, "EP12345674ETH9803151M3103148<<<<<<<<<<<<<<<6",
                (28, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1)

    # Simulate degradation
    # 1. Add noise
    noise = np.random.normal(0, 12, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 2. Slight blur (low quality scan)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)

    # 3. Uneven lighting — gradient overlay
    gradient = np.linspace(0.85, 1.05, img.shape[1])
    gradient = np.tile(gradient, (img.shape[0], 1))
    for c in range(3):
        img[:, :, c] = np.clip(img[:, :, c] * gradient, 0, 255).astype(np.uint8)

    # 4. Slight rotation (scanned at angle)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 1.5, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderValue=(230, 228, 220))

    cv2.imwrite(output_path, img)
    print(f"  Synthetic test image saved: {output_path}")
    return output_path


def run_pipeline_test(image_path):
    """Run full pipeline on image and print results."""
    print("\n" + "="*60)
    print("  OCR PIPELINE TEST")
    print("="*60)

    print("\n[1] Preprocessing...")
    stages = preprocess_image(image_path)
    print(f"    ✓ {len(stages)} stages completed: {', '.join(stages.keys())}")

    print("\n[2] Document region extraction (contour detection)...")
    doc_color, doc_binary, region_found = extract_document_region(stages)
    print(f"    ✓ Region detected: {region_found}")
    print(f"    ✓ Extracted region size: {doc_binary.shape}")

    print("\n[3] Running Tesseract OCR...")
    raw_text = run_ocr(doc_binary)
    lines = [l for l in raw_text.split('\n') if l.strip()]
    print(f"    ✓ Extracted {len(lines)} non-empty lines")

    print("\n[4] Field extraction...")
    fields = extract_fields(raw_text)

    print("\n" + "-"*60)
    print("  EXTRACTED FIELDS")
    print("-"*60)
    print(f"  Name:            {fields['name'] or 'Not detected'}")
    print(f"  Document No:     {fields['document_number'] or 'Not detected'}")
    print(f"  Date of Birth:   {fields['date_of_birth'] or 'Not detected'}")
    print(f"  Expiry Date:     {fields['expiry_date'] or 'Not detected'}")
    print(f"  Nationality:     {fields['nationality'] or 'Not detected'}")
    print(f"  Confidence:      {fields['confidence'].upper()}")
    print(f"  MRZ Lines found: {len(fields['mrz_lines'])}")

    if fields['mrz_lines']:
        print("\n  MRZ Lines:")
        for line in fields['mrz_lines']:
            print(f"    {line}")

    print("\n  Raw OCR (first 300 chars):")
    print(f"    {raw_text[:300].replace(chr(10), ' ')}")
    print("\n" + "="*60)
    print("  PIPELINE TEST COMPLETE")
    print("="*60 + "\n")

    return fields


if __name__ == "__main__":
    test_img_path = "/tmp/test_passport.jpg"

    print("\nGenerating synthetic degraded test image...")
    create_synthetic_id(test_img_path)

    fields = run_pipeline_test(test_img_path)

    # Basic assertions
    passed = 0
    total = 0

    checks = [
        ("Pipeline produces fields dict", isinstance(fields, dict)),
        ("Confidence level set", fields.get("confidence") in ["low", "medium", "high"]),
        ("Raw text extracted", bool(fields.get("full_text", "").strip())),
    ]

    print("  Assertions:")
    for name, result in checks:
        total += 1
        status = "✓ PASS" if result else "✗ FAIL"
        if result:
            passed += 1
        print(f"    {status}  {name}")

    print(f"\n  Result: {passed}/{total} checks passed\n")
    sys.exit(0 if passed == total else 1)
