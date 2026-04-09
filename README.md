# PDF Form Detect and Fill

Detect form fields in flat (non-fillable) PDF forms, create fillable AcroForm overlays, and optionally fill them from JSON data.

## What it does

1. Renders PDF pages to images using PyMuPDF
2. Detects form fields (text fields, checkboxes) using OpenCV edge detection or CommonForms ML
3. Labels detected fields by matching nearby text via proximity analysis
4. Creates an AcroForm overlay making the PDF fillable in any PDF viewer
5. Optionally fills the form from a JSON file
6. Optionally sends annotated images to a vision model (Gemini) for label verification

## Installation

### With Poetry (recommended)

```bash
git clone https://github.com/Jordanm37/pdf-form-detect-and-fill.git
cd pdf-form-detect-and-fill
poetry install
```

### With pip

```bash
pip install .
```

### With CommonForms ML support

```bash
poetry install --with ml
# or: pip install ".[ml]"
```

## Usage

### CLI

```bash
# Basic detection (OpenCV engine, page 0)
pdf-form-detect input.pdf --output-dir ./out

# CommonForms ML engine (higher accuracy, requires commonforms package)
pdf-form-detect input.pdf --engine commonforms --output-dir ./out

# All pages
pdf-form-detect input.pdf --all-pages --output-dir ./out

# Detect + fill from JSON
pdf-form-detect input.pdf --fill values.json --output-dir ./out

# Specific page, higher DPI, with vision verification
pdf-form-detect input.pdf --page 2 --dpi 300 --vision --output-dir ./out
```

### CLI Options

| Option | Default | Description |
|---|---|---|
| `--page N` | `0` | Page number (0-indexed) |
| `--output-dir DIR` | `./out` | Output directory |
| `--engine {opencv,commonforms}` | `opencv` | Detection engine |
| `--all-pages` | off | Process all pages |
| `--fill FILE` | none | JSON file with field values |
| `--vision` | off | Use Gemini vision model for label verification |
| `--dpi N` | `200` | Render resolution |

### As a Python library

```python
from pdf_form_tools.detect import render_page, detect_boxes, extract_text_blocks, match_labels
from pdf_form_tools.fill import create_acroform, fill_form

img, page, scale = render_page("form.pdf", page_num=0, dpi=200)
boxes = detect_boxes(img, scale)
text_blocks = extract_text_blocks(page)
boxes = match_labels(boxes, text_blocks)
create_acroform("form.pdf", boxes, "form_fillable.pdf", page_num=0)
```

### As a Claude Code plugin

Install the skill by adding the repo path to your Claude Code configuration. The skill file is at `skills/pdf-form-detect-and-fill/pdf-form-detect-and-fill.md`.

## Output Files

The tool writes to the output directory:

- `{name}_page{N}.png` -- rendered page image
- `{name}_page{N}_annotated.png` -- image with numbered field boxes
- `{name}_fillable.pdf` -- PDF with AcroForm fields overlaid
- `{name}_fields.json` -- detected fields with coordinates, types, and labels
- `{name}_filled.pdf` -- filled PDF (only when `--fill` is used)

## JSON Fill Format

A flat object mapping field names to values:

```json
{
  "p0_f1_Company_Name": "Acme Corp",
  "p0_f2_Address": "123 Main St",
  "p0_f3_I_agree": true
}
```

Field names use the pattern `p{page}_f{id}_{label}`. Run detection first to get `_fields.json` which lists all field names. Use `true`/`false` for checkboxes, strings for text fields.

## Detection Engines

**OpenCV** (default): Adaptive thresholding + Canny edge detection + contour analysis. No ML dependencies. Works offline. Good for clean forms with clear rectangular fields.

**CommonForms**: Uses FFDNet (RF-DETR trained on 450K+ form pages). Higher accuracy for complex or noisy forms. Requires `pip install commonforms`.

## Environment Variables

- `GOOGLE_API_KEY` or `GEMINI_API_KEY`: Required for `--vision` flag (Gemini vision model verification)

## License

MIT
