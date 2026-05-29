# Passport & ID Card OCR Recognition System

**Undergraduate Thesis Project — Mekelle Institute of Technology**  
**Author:** Amanuel Afwerki  
**Program:** B.Sc. Computer Science and Engineering (GPA: 3.95/4.00)

---

## Overview

This project implements an end-to-end OCR pipeline for extracting structured data from passport and national ID card images. The core research motivation was robustness: identity documents in real-world institutional settings — particularly across Ethiopia — are frequently worn, low-resolution, or partially damaged. Standard OCR tools fail on these inputs without careful preprocessing.

The key research finding from this project:

> **Preprocessing robustness is the primary bottleneck in document OCR, not the OCR model itself.** A well-engineered preprocessing pipeline consistently outperforms a stronger OCR model applied to raw input.

---

## Pipeline Architecture

```
Input Image
    │
    ▼
[1] Resize & Normalise
    │
    ▼
[2] Bilateral Filter (noise reduction, edge-preserving)
    │
    ▼
[3] CLAHE Contrast Enhancement (handles uneven lighting)
    │
    ▼
[4] Adaptive Binarisation (handles shadows, degradation)
    │
    ▼
[5] Morphological Cleanup (remove noise dots)
    │
    ▼
[6] Contour Detection (extract document boundary)
    │
    ▼
[7] Tesseract OCR
    │
    ▼
[8] MRZ Parsing / Visual Field Extraction
    │
    ▼
Structured Output: Name, DOB, Document No, Expiry, Nationality
```

---

## Features

- **Degradation-resistant preprocessing** — bilateral filtering + CLAHE handles worn, faded, or unevenly lit documents
- **Adaptive binarisation** — performs well where global thresholding fails
- **Contour-based document extraction** — automatically locates and crops the document region
- **Dual extraction modes** — MRZ (Machine Readable Zone) parsing for passports; visual field parsing fallback for other IDs
- **Web interface** — drag-and-drop image upload with pipeline stage visualisation
- **Confidence scoring** — high/medium/low based on whether MRZ was detected

---

## Tech Stack

| Component | Technology |
|---|---|
| Preprocessing | Python, OpenCV |
| OCR Engine | Tesseract OCR (via pytesseract) |
| Web Backend | Flask |
| Frontend | HTML5, CSS3, Vanilla JS |
| Image Processing | NumPy, Pillow |

---

## Installation

### Prerequisites

- Python 3.9+
- Tesseract OCR installed on your system

**Install Tesseract:**

```bash
# Ubuntu / Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract

# Windows
# Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
```

### Setup

```bash
# Clone the repository
git clone https://github.com/amaneth404/passport-ocr
cd passport-ocr

# Install Python dependencies
pip install -r requirements.txt
```

---

## Usage

### Run the web app

```bash
python app.py
```

Then open `http://localhost:5050` in your browser.

Upload a passport or ID card image — the interface shows all preprocessing stages and extracted fields.

### Run the pipeline test

```bash
python test_pipeline.py
```

This generates a synthetic degraded passport image and runs the full pipeline, printing extracted fields and stage results.

### Use the engine directly in Python

```python
from src.ocr_engine import process_document

result = process_document("path/to/passport.jpg")

print(result["fields"]["name"])
print(result["fields"]["document_number"])
print(result["fields"]["date_of_birth"])
print(result["region_detected"])   # True if document boundary was found
print(result["fields"]["confidence"])  # 'high', 'medium', or 'low'
```

---

## Pipeline Stage Examples

When you upload an image via the web app, the interface shows each preprocessing stage:

| Stage | Description |
|---|---|
| Original | Raw input image |
| Grayscale | Colour removed |
| CLAHE Enhanced | Contrast normalised — improves legibility on faded documents |
| Binarised | Adaptive threshold — converts to black/white |
| Doc Region | Contour-detected and cropped document area |

---

## Project Structure

```
passport-ocr/
├── app.py                  # Flask web application
├── test_pipeline.py        # Pipeline test with synthetic image
├── requirements.txt        # Python dependencies
├── src/
│   └── ocr_engine.py       # Core preprocessing + OCR engine
├── templates/
│   └── index.html          # Web interface
└── static/
    └── uploads/            # Temporary upload directory (auto-cleaned)
```

---

## Research Notes

### Why CLAHE over standard histogram equalisation?
Standard histogram equalisation applies globally, which over-amplifies contrast in already-clear regions while under-correcting degraded areas. CLAHE (Contrast Limited Adaptive Histogram Equalisation) operates on local tiles with a contrast limit, which handles the uneven lighting common in scanned documents much more effectively.

### Why bilateral filter over Gaussian blur?
Gaussian blur reduces noise but also blurs text edges, which hurts OCR accuracy. The bilateral filter reduces noise while preserving the sharp transitions at character edges — significantly better for text-heavy documents.

### Why adaptive binarisation?
Global thresholding (Otsu's method) picks a single threshold for the whole image. On worn documents with uneven backgrounds, this causes large regions to be completely lost. Adaptive thresholding calculates a local threshold per region, preserving text in both light and dark areas of the same document.

### MRZ vs visual field parsing
Passports contain a Machine Readable Zone (MRZ) — two lines of standardised text at the bottom following ICAO 9303 format. When detected, MRZ parsing is used (high confidence). For documents without a clear MRZ, the system falls back to keyword-based visual field extraction (medium confidence).

---

## Limitations

- OCR accuracy on very low resolution images (below ~150 DPI) remains a challenge
- Non-Latin scripts (Amharic, Arabic) require language-specific Tesseract models
- Handwritten fields are not supported in the current version
- Heavy physical damage (torn sections) reduces extraction confidence

---

## Future Work

- Fine-tune a CNN-based text detector (e.g. EAST or CRAFT) as a replacement for contour detection
- Add Amharic language support via Tesseract language packs
- Train a document classifier to distinguish passport vs national ID vs driver's licence
- Benchmark against a real annotated dataset of degraded Ethiopian identity documents

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Contact

**Amanuel Afwerki**  
📧 mulugetaamanuel840@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/amanuel-mulugeta-9b101a2b1)  
🐙 [GitHub](https://github.com/amaneth404)
