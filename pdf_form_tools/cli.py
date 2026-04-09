"""
CLI entrypoint for PDF form detection and filling.

Usage:
  pdf-form-detect input.pdf [--page 0] [--output-dir ./out] [--fill fields.json] [--vision]
  pdf-form-detect input.pdf --engine commonforms --all-pages
"""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import cv2
import fitz  # pymupdf

from pdf_form_tools.detect import (
    DetectedBox,
    render_page,
    detect_boxes,
    detect_boxes_commonforms_direct,
    extract_text_blocks,
    match_labels,
    annotate_image,
    vision_annotate,
)
from pdf_form_tools.fill import create_acroform, fill_form


def run_pipeline(
    pdf_path: str,
    page_num: int = 0,
    output_dir: str = "./out",
    use_vision: bool = False,
    fill_json: Optional[str] = None,
    dpi: int = 200,
    engine: str = "opencv",
) -> dict:
    """
    Full pipeline: detect -> label -> annotate -> (vision) -> create AcroForm.
    engine: "opencv" (edge detection) or "commonforms" (FFDNet ML model)
    Returns dict with paths to outputs and field data.
    """
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(pdf_path).stem

    print(f"[1/7] Rendering page {page_num} at {dpi} DPI...")
    img, page, scale = render_page(pdf_path, page_num, dpi)
    img_path = os.path.join(output_dir, f"{stem}_page{page_num}.png")
    cv2.imwrite(img_path, img)
    print(f"  Image: {img.shape[1]}x{img.shape[0]}")

    if engine == "commonforms":
        print("[*] Using CommonForms (FFDetr ML model) -- direct end-to-end mode...")
        acroform_path = os.path.join(output_dir, f"{stem}_fillable.pdf")
        detect_boxes_commonforms_direct(pdf_path, acroform_path)
        # Read back the created fields for reporting
        doc_out = fitz.open(acroform_path)
        boxes = []
        for pg in doc_out:
            for w in pg.widgets():
                bt = (
                    "checkbox"
                    if w.field_type == fitz.PDF_WIDGET_TYPE_CHECKBOX
                    else "textfield"
                )
                boxes.append(
                    DetectedBox(
                        id=len(boxes) + 1,
                        x=int(w.rect.x0 * scale),
                        y=int(w.rect.y0 * scale),
                        w=int(w.rect.width * scale),
                        h=int(w.rect.height * scale),
                        box_type=bt,
                        label=w.field_name,
                        pdf_x=w.rect.x0,
                        pdf_y=w.rect.y0,
                        pdf_w=w.rect.width,
                        pdf_h=w.rect.height,
                    )
                )
        doc_out.close()
        print(
            f"  Found {len(boxes)} fields "
            f"({sum(1 for b in boxes if b.box_type == 'checkbox')} checkboxes, "
            f"{sum(1 for b in boxes if b.box_type == 'textfield')} textfields)"
        )

        # Still do label matching + annotated image for the current page
        text_blocks = extract_text_blocks(page)
        page_boxes = [b for b in boxes if int(b.pdf_y) < page.rect.height + 10]
        match_labels(page_boxes, text_blocks)
        annotated = annotate_image(img, page_boxes)
        annotated_path = os.path.join(
            output_dir, f"{stem}_page{page_num}_annotated.png"
        )
        cv2.imwrite(annotated_path, annotated)

        fields_data = [asdict(b) for b in boxes]
        fields_path = os.path.join(output_dir, f"{stem}_fields.json")
        with open(fields_path, "w") as f:
            json.dump(fields_data, f, indent=2)

        print(f"  AcroForm PDF: {acroform_path}")
        print(f"  Fields JSON: {fields_path}")
        return {
            "acroform": acroform_path,
            "fields_json": fields_path,
            "boxes": fields_data,
        }
    else:
        print("[2/7] Detecting boxes (OpenCV edge detection + contours)...")
        boxes = detect_boxes(img, scale)

    print(
        f"  Found {len(boxes)} boxes "
        f"({sum(1 for b in boxes if b.box_type == 'checkbox')} checkboxes, "
        f"{sum(1 for b in boxes if b.box_type == 'textfield')} textfields)"
    )

    print("[3/7] Extracting text blocks from PDF...")
    text_blocks = extract_text_blocks(page)
    print(f"  Found {len(text_blocks)} text blocks")

    print("[4/7] Matching labels to boxes by proximity...")
    boxes = match_labels(boxes, text_blocks)
    labeled = sum(1 for b in boxes if b.label)
    print(f"  Labeled {labeled}/{len(boxes)} fields")

    print("[5/7] Creating annotated image...")
    annotated = annotate_image(img, boxes)
    annotated_path = os.path.join(output_dir, f"{stem}_page{page_num}_annotated.png")
    cv2.imwrite(annotated_path, annotated)
    print(f"  Saved: {annotated_path}")

    if use_vision:
        print("[6/7] Sending to vision model for verification...")
        boxes = vision_annotate(annotated_path, boxes)
    else:
        print("[6/7] Skipping vision model (use --vision to enable)")

    print("[7/7] Creating AcroForm PDF...")
    acroform_path = os.path.join(output_dir, f"{stem}_fillable.pdf")
    create_acroform(pdf_path, boxes, acroform_path, page_num)
    print(f"  Saved: {acroform_path}")

    # Save field data as JSON
    fields_path = os.path.join(output_dir, f"{stem}_fields.json")
    fields_data = [asdict(b) for b in boxes]
    with open(fields_path, "w") as f:
        json.dump(fields_data, f, indent=2)
    print(f"  Fields JSON: {fields_path}")

    # If fill data provided, fill the form
    if fill_json:
        print(f"\n[FILL] Filling form from {fill_json}...")
        filled_path = os.path.join(output_dir, f"{stem}_filled.pdf")
        fill_form(acroform_path, fill_json, filled_path)
        print(f"  Filled PDF: {filled_path}")

    # Summary
    print(f"\n{'='*60}")
    print(f"DETECTED FIELDS ({len(boxes)}):")
    print(f"{'='*60}")
    for b in boxes:
        type_icon = "[x]" if b.box_type == "checkbox" else "[_]"
        label_str = b.label[:50] if b.label else "(no label)"
        try:
            print(f"  {type_icon} #{b.id:3d}  {b.box_type:12s}  {label_str}")
        except UnicodeEncodeError:
            print(
                f"  {type_icon} #{b.id:3d}  {b.box_type:12s}  "
                f"{label_str.encode('ascii', 'replace').decode()}"
            )
    print(f"{'='*60}")

    return {
        "image": img_path,
        "annotated": annotated_path,
        "acroform": acroform_path,
        "fields_json": fields_path,
        "boxes": fields_data,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Detect form fields in flat PDFs and create fillable AcroForm overlays"
    )
    parser.add_argument("pdf", help="Path to input PDF")
    parser.add_argument(
        "--page", type=int, default=0, help="Page number (0-indexed, default: 0)"
    )
    parser.add_argument(
        "--output-dir", default="./out", help="Output directory (default: ./out)"
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Use vision model (Gemini) for label verification",
    )
    parser.add_argument(
        "--fill", help="Path to JSON file with field values to fill"
    )
    parser.add_argument(
        "--dpi", type=int, default=200, help="Render DPI (default: 200)"
    )
    parser.add_argument(
        "--all-pages", action="store_true", help="Process all pages"
    )
    parser.add_argument(
        "--engine",
        choices=["opencv", "commonforms"],
        default="opencv",
        help="Detection engine: opencv (no ML deps) or commonforms (FFDNet ML model)",
    )
    args = parser.parse_args()

    if args.all_pages:
        doc = fitz.open(args.pdf)
        num_pages = len(doc)
        doc.close()
        for p in range(num_pages):
            print(f"\n{'#'*60}")
            print(f"# PAGE {p+1}/{num_pages}")
            print(f"{'#'*60}\n")
            run_pipeline(
                args.pdf,
                p,
                args.output_dir,
                args.vision,
                args.fill,
                args.dpi,
                args.engine,
            )
    else:
        run_pipeline(
            args.pdf,
            args.page,
            args.output_dir,
            args.vision,
            args.fill,
            args.dpi,
            args.engine,
        )


if __name__ == "__main__":
    main()
