---
description: Detect form fields in flat (non-fillable) PDFs and create fillable AcroForm overlays. Supports OpenCV edge detection and CommonForms ML (FFDNet) engines. Can fill forms from JSON.
allowed-tools:
  - Bash
  - Read
  - Write
  - Glob
  - Grep
  - Agent
---

# PDF Form Detection and Filling

This tool detects form fields in flat (non-fillable) PDF forms, creates fillable AcroForm overlays, and optionally fills them from JSON data.

## Installation

The tool is installed as a Python package. Ensure it is available:

```bash
cd C:/dev/GitHub/pdf-form-detect-and-fill && poetry install
```

## Detection Engines

### OpenCV (default, no ML dependencies)
Uses adaptive thresholding, Canny edge detection, and contour analysis to find rectangular form fields. Classifies fields as textfield or checkbox based on size and aspect ratio. Works offline with no model downloads.

### CommonForms (ML-based, higher accuracy)
Uses FFDNet (RF-DETR model trained on 450K+ form pages). Requires the `commonforms` package. Produces more accurate results for complex forms. Run with `--engine commonforms`.

## Commands

### Detect fields in a single page (OpenCV)
```bash
cd C:/dev/GitHub/pdf-form-detect-and-fill && poetry run pdf-form-detect /path/to/form.pdf --output-dir ./out
```

### Detect fields using CommonForms ML
```bash
cd C:/dev/GitHub/pdf-form-detect-and-fill && poetry run pdf-form-detect /path/to/form.pdf --engine commonforms --output-dir ./out
```

### Process all pages
```bash
cd C:/dev/GitHub/pdf-form-detect-and-fill && poetry run pdf-form-detect /path/to/form.pdf --all-pages --output-dir ./out
```

### Detect and fill from JSON
```bash
cd C:/dev/GitHub/pdf-form-detect-and-fill && poetry run pdf-form-detect /path/to/form.pdf --fill /path/to/values.json --output-dir ./out
```

### With vision model verification (requires GOOGLE_API_KEY)
```bash
cd C:/dev/GitHub/pdf-form-detect-and-fill && poetry run pdf-form-detect /path/to/form.pdf --vision --output-dir ./out
```

### Specific page at higher DPI
```bash
cd C:/dev/GitHub/pdf-form-detect-and-fill && poetry run pdf-form-detect /path/to/form.pdf --page 2 --dpi 300 --output-dir ./out
```

## Pipeline Output

The tool produces these files in the output directory:
- `{name}_page{N}.png` -- rendered page image
- `{name}_page{N}_annotated.png` -- image with numbered field overlays
- `{name}_fillable.pdf` -- PDF with AcroForm fields added
- `{name}_fields.json` -- JSON array of all detected fields with coordinates and labels
- `{name}_filled.pdf` -- (only with --fill) PDF with fields populated from JSON

## JSON Fill Format

The fill JSON is a flat object mapping AcroForm field names to values:

```json
{
  "p0_f1_Company_Name": "Acme Corp",
  "p0_f2_Address": "123 Main St",
  "p0_f3_I_agree": true
}
```

Field names follow the pattern `p{page}_f{id}_{label}` where label is derived from nearby text. Run detection first to get the `_fields.json` file which lists all field names.

For checkboxes, use `true` or `false`. For text fields, use strings.

## Workflow for Claude

When asked to detect and fill a PDF form:

1. Run detection to identify fields and generate `_fields.json`
2. Read the `_fields.json` to see detected field names and labels
3. Create a fill JSON mapping field names to the desired values
4. Run the tool again with `--fill` pointing to the fill JSON
5. Report the output file paths to the user

When the user provides a flat PDF and asks to make it fillable, run the detection pipeline. When they also provide data to fill in, create the fill JSON and run the full pipeline with `--fill`.
