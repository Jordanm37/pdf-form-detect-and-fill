"""
AcroForm creation and form filling from JSON data.
"""

import json
import os

import fitz  # pymupdf

from pdf_form_tools.detect import DetectedBox


def create_acroform(
    pdf_path: str,
    boxes: list[DetectedBox],
    output_path: str,
    page_num: int = 0,
) -> str:
    """
    Create a copy of the PDF with AcroForm fields overlaid at detected positions.
    Uses pymupdf Widget API. Appends to existing file if it exists (multi-page).
    """
    # If output already exists, open that (for multi-page accumulation)
    if os.path.exists(output_path):
        doc = fitz.open(output_path)
    else:
        doc = fitz.open(pdf_path)

    if page_num >= len(doc):
        print(f"  WARN: page {page_num} out of range, skipping AcroForm")
        doc.close()
        return output_path

    page = doc[page_num]

    for box in boxes:
        rect = fitz.Rect(
            box.pdf_x, box.pdf_y, box.pdf_x + box.pdf_w, box.pdf_y + box.pdf_h
        )

        # Sanitize field name -- include page number for uniqueness
        label_part = box.label[:30].replace(" ", "_") if box.label else ""
        field_name = (
            f"p{page_num}_f{box.id}_{label_part}"
            if label_part
            else f"p{page_num}_f{box.id}"
        )
        field_name = "".join(c for c in field_name if c.isalnum() or c in "_-")

        if box.box_type == "checkbox":
            widget = fitz.Widget()
            widget.field_type = fitz.PDF_WIDGET_TYPE_CHECKBOX
            widget.field_name = field_name
            widget.rect = rect
            widget.field_value = False
            widget.border_color = (0, 0, 0)
        else:
            widget = fitz.Widget()
            widget.field_type = fitz.PDF_WIDGET_TYPE_TEXT
            widget.field_name = field_name
            widget.rect = rect
            widget.field_value = ""
            widget.text_fontsize = 0  # auto-size
            widget.border_color = (0.5, 0.5, 0.5)
            widget.fill_color = (1, 1, 0.9)  # light yellow background

        page.add_widget(widget)

    doc.save(output_path)
    doc.close()
    return output_path


def fill_form(pdf_path: str, fields_json: str, output_path: str) -> str:
    """Fill an AcroForm PDF using a JSON mapping of field_name -> value."""
    with open(fields_json) as f:
        values = json.load(f)

    doc = fitz.open(pdf_path)
    for page in doc:
        for widget in page.widgets():
            name = widget.field_name
            if name in values:
                val = values[name]
                if widget.field_type == fitz.PDF_WIDGET_TYPE_CHECKBOX:
                    widget.field_value = bool(val)
                else:
                    widget.field_value = str(val)
                widget.update()

    doc.save(output_path)
    doc.close()
    return output_path
