"""
Detection, labeling, and annotation for PDF form fields.

Two detection backends:
  - OpenCV edge detection + contour finding (no ML dependencies)
  - CommonForms FFDNet (YOLO11, trained on 450K+ form pages)
"""

import base64
import json
import os
from dataclasses import dataclass

import cv2
import fitz  # pymupdf
import numpy as np


# -- Data structures --------------------------------------------------------


@dataclass
class DetectedBox:
    """A rectangular region detected as a form field."""

    id: int
    x: int  # top-left x in image coords
    y: int  # top-left y in image coords
    w: int  # width
    h: int  # height
    box_type: str  # "textfield", "checkbox", "radio", "unknown"
    label: str = ""
    confidence: float = 0.0
    # PDF coordinates (for AcroForm creation)
    pdf_x: float = 0.0
    pdf_y: float = 0.0
    pdf_w: float = 0.0
    pdf_h: float = 0.0


@dataclass
class TextBlock:
    """A text span extracted from the PDF."""

    text: str
    x: float
    y: float
    w: float
    h: float
    page: int


# -- Step 1: Render PDF page to image --------------------------------------


def render_page(
    pdf_path: str, page_num: int = 0, dpi: int = 200
) -> tuple[np.ndarray, fitz.Page, float]:
    """Render a PDF page to a numpy array. Returns (image, page, scale_factor)."""
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    scale = dpi / 72.0
    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img, page, scale


# -- Step 2a: CommonForms ML detection (FFDNet) -----------------------------


def _patch_commonforms_nms():
    """
    Monkey-patch CommonForms to fix a supervision NMS bug where
    data arrays have mismatched sizes with detection arrays.
    """
    import commonforms.inference as cfi
    import logging

    def patched_extract(self, pages, confidence=0.4, image_size=1120, batch_size=3):
        from commonforms.inference import batch, Widget, BoundingBox, sort_widgets

        image_size = 1024
        results = []
        for b in batch([p.image for p in pages], n=batch_size):
            predictions = self.model.predict(b, threshold=confidence)
            if len(pages) == 1 or batch_size == 1:
                predictions = [predictions]
            results.extend(predictions)

        widgets = {}
        for page_ix, detections in enumerate(results):
            logging.info(f"  Page {page_ix}: {len(detections)} fields detected")

            xyxy = detections.xyxy
            confs = detections.confidence
            cls_ids = detections.class_id

            # Manual NMS (supervision's with_nms crashes on data size mismatch)
            keep = []
            for j in range(len(xyxy)):
                should_keep = True
                for k in keep:
                    x1 = max(xyxy[j][0], xyxy[k][0])
                    y1 = max(xyxy[j][1], xyxy[k][1])
                    x2 = min(xyxy[j][2], xyxy[k][2])
                    y2 = min(xyxy[j][3], xyxy[k][3])
                    inter = max(0, x2 - x1) * max(0, y2 - y1)
                    a1 = (xyxy[j][2] - xyxy[j][0]) * (xyxy[j][3] - xyxy[j][1])
                    a2 = (xyxy[k][2] - xyxy[k][0]) * (xyxy[k][3] - xyxy[k][1])
                    iou = (
                        inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0
                    )
                    if iou > 0.1 and confs[j] < confs[k]:
                        should_keep = False
                        break
                if should_keep:
                    keep.append(j)

            logging.info(f"    {len(keep)} after NMS")
            widgets[page_ix] = []

            for idx in keep:
                box = xyxy[idx]
                x0 = box[0] / pages[page_ix].image.width
                x1_c = box[2] / pages[page_ix].image.width
                y0 = box[1] / pages[page_ix].image.height
                y1_c = box[3] / pages[page_ix].image.height
                widget_type = self.id_to_cls[cls_ids[idx]]
                widgets[page_ix].append(
                    Widget(
                        widget_type=widget_type,
                        bounding_box=BoundingBox(x0=x0, y0=y0, x1=x1_c, y1=y1_c),
                        page=page_ix,
                    )
                )
            widgets[page_ix] = sort_widgets(widgets[page_ix])

        return widgets

    cfi.FFDetrDetector.extract_widgets = patched_extract


def detect_boxes_commonforms_direct(
    pdf_path: str, output_path: str, confidence: float = 0.3
) -> str:
    """
    Use CommonForms end-to-end: flat PDF -> fillable PDF with AcroForm fields.
    Uses FFDetr model (RF-DETR, trained on 450K+ form pages).
    """
    try:
        _patch_commonforms_nms()
        from commonforms import prepare_form

        prepare_form(
            pdf_path,
            output_path,
            model_or_path="FFDetr",
            confidence=confidence,
            device="cpu",
        )
        return output_path
    except ImportError:
        print("  ERROR: commonforms not installed. Run: pip install commonforms")
        return ""


# -- Step 2b: OpenCV edge detection (fallback) ------------------------------


def detect_boxes(
    img: np.ndarray,
    scale: float,
    min_box_area: int = 400,
    max_box_area_ratio: float = 0.5,
    checkbox_max_side: int = 40,
) -> list[DetectedBox]:
    """
    Use Canny edge detection + contour finding to locate rectangular form fields.
    Classifies boxes as checkbox (small square) or textfield (wider rectangle).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold to handle varying backgrounds
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )
    # Morphological operations to clean up
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    horizontal = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h)
    vertical = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v)
    combined = cv2.add(horizontal, vertical)

    # Also try Canny for cleaner edges
    edges = cv2.Canny(gray, 50, 150)
    combined = cv2.add(combined, edges)

    # Dilate to connect nearby edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    combined = cv2.dilate(combined, kernel, iterations=1)

    contours, _ = cv2.findContours(combined, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    img_area = img.shape[0] * img.shape[1]
    scaled_min = int(min_box_area * (scale / 2.5) ** 2)
    scaled_checkbox_max = int(checkbox_max_side * (scale / 2.5))

    boxes = []
    seen_rects = []  # for deduplication

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < scaled_min or area > img_area * max_box_area_ratio:
            continue

        # Approximate to polygon
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        # Must be roughly rectangular (4 corners, or close)
        if len(approx) < 4 or len(approx) > 8:
            continue

        x, y, w, h = cv2.boundingRect(approx)

        # Aspect ratio filter -- skip very tall/narrow shapes (likely not fields)
        aspect = w / max(h, 1)
        if aspect < 0.3 or aspect > 30:
            continue

        # Height filter -- form fields have reasonable heights
        if h < 8 or h > img.shape[0] * 0.3:
            continue

        # Dedup: skip if very close to an existing box
        is_dup = False
        for sx, sy, sw, sh in seen_rects:
            if (
                abs(x - sx) < 10
                and abs(y - sy) < 10
                and abs(w - sw) < 20
                and abs(h - sh) < 20
            ):
                is_dup = True
                break
        if is_dup:
            continue
        seen_rects.append((x, y, w, h))

        # Classify: checkbox vs textfield
        if w <= scaled_checkbox_max and h <= scaled_checkbox_max and 0.6 < aspect < 1.7:
            box_type = "checkbox"
        else:
            box_type = "textfield"

        # Convert back to PDF coordinates
        pdf_x = x / scale
        pdf_y = y / scale
        pdf_w = w / scale
        pdf_h = h / scale

        boxes.append(
            DetectedBox(
                id=0,
                x=x,
                y=y,
                w=w,
                h=h,
                box_type=box_type,
                pdf_x=pdf_x,
                pdf_y=pdf_y,
                pdf_w=pdf_w,
                pdf_h=pdf_h,
            )
        )

    # Filter out boxes that are likely noise
    filtered = []
    for box in boxes:
        # Skip very small boxes
        if box.w < 15 or box.h < 10:
            continue
        # Skip boxes inside the top 12% of page (header/title area often noisy)
        if box.y < img.shape[0] * 0.12 and box.h < 60:
            continue
        # Skip boxes in the bottom 6% (footer area)
        if box.y > img.shape[0] * 0.94 and box.h < 30:
            continue
        filtered.append(box)
    boxes = filtered

    # Remove boxes that are fully contained inside another (keep the outer one)
    non_nested = []
    for i, a in enumerate(boxes):
        is_inside = False
        for j, b in enumerate(boxes):
            if i == j:
                continue
            if (
                a.x >= b.x - 3
                and a.y >= b.y - 3
                and a.x + a.w <= b.x + b.w + 3
                and a.y + a.h <= b.y + b.h + 3
                and b.w * b.h > a.w * a.h * 1.5
            ):
                is_inside = True
                break
        if not is_inside:
            non_nested.append(a)
    boxes = non_nested

    # Sort top-to-bottom, left-to-right (reading order)
    boxes.sort(key=lambda b: (b.y // 20, b.x))
    for i, box in enumerate(boxes):
        box.id = i + 1

    return boxes


# -- Step 3: Extract text + positions from PDF ------------------------------


def extract_text_blocks(page: fitz.Page) -> list[TextBlock]:
    """Extract text spans with bounding boxes from a PDF page."""
    blocks = []
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:  # text blocks only
            continue
        for line in block.get("lines", []):
            line_text = ""
            x0, y0, x1, y1 = line["bbox"]
            for span in line.get("spans", []):
                line_text += span["text"]
            line_text = line_text.strip()
            if line_text:
                blocks.append(
                    TextBlock(
                        text=line_text,
                        x=x0,
                        y=y0,
                        w=x1 - x0,
                        h=y1 - y0,
                        page=page.number,
                    )
                )
    return blocks


# -- Step 4: Match labels to boxes by proximity -----------------------------


def match_labels(
    boxes: list[DetectedBox],
    text_blocks: list[TextBlock],
    max_dist: float = 200,
) -> list[DetectedBox]:
    """
    For each detected box, find the closest text block to its left or above.
    This text becomes the field label.
    """
    for box in boxes:
        best_label = ""
        best_dist = max_dist
        box_cx = box.pdf_x + box.pdf_w / 2
        box_cy = box.pdf_y + box.pdf_h / 2

        for tb in text_blocks:
            tb_cx = tb.x + tb.w / 2
            tb_cy = tb.y + tb.h / 2

            # Prefer labels to the left or above the box
            # Left: text is to the left, roughly same vertical position
            if tb_cx < box.pdf_x and abs(tb_cy - box_cy) < box.pdf_h * 2:
                dist = box.pdf_x - (tb.x + tb.w)
                if 0 < dist < best_dist:
                    best_dist = dist
                    best_label = tb.text

            # Above: text is above, roughly same horizontal position
            if tb_cy < box.pdf_y and abs(tb_cx - box_cx) < box.pdf_w * 1.5:
                dist = box.pdf_y - (tb.y + tb.h)
                if 0 < dist < best_dist * 1.5:  # slight penalty for above vs left
                    best_dist = dist * 0.8
                    best_label = tb.text

            # Directly left inline (common for checkbox + label)
            if (
                abs(tb_cy - box_cy) < 8
                and tb.x + tb.w < box.pdf_x + 5
                and box.pdf_x - (tb.x + tb.w) < 150
            ):
                dist = box.pdf_x - (tb.x + tb.w)
                if dist < best_dist:
                    best_dist = dist
                    best_label = tb.text

            # Label to the RIGHT of checkbox (common: checkbox then label text)
            if (
                box.box_type == "checkbox"
                and abs(tb_cy - box_cy) < 8
                and tb.x > box.pdf_x + box.pdf_w - 5
                and tb.x - (box.pdf_x + box.pdf_w) < 100
            ):
                dist = tb.x - (box.pdf_x + box.pdf_w)
                if dist < best_dist:
                    best_dist = dist
                    best_label = tb.text

        box.label = best_label
    return boxes


# -- Step 5: Annotate image with numbered fields ----------------------------


def annotate_image(img: np.ndarray, boxes: list[DetectedBox]) -> np.ndarray:
    """Draw numbered bounding boxes on the image."""
    annotated = img.copy()
    for box in boxes:
        color = (0, 0, 255) if box.box_type == "checkbox" else (255, 0, 0)
        cv2.rectangle(
            annotated, (box.x, box.y), (box.x + box.w, box.y + box.h), color, 2
        )

        # Number label
        label = f"{box.id}"
        font_scale = 0.5
        thickness = 1
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        # Background for readability
        cv2.rectangle(
            annotated,
            (box.x - 1, box.y - th - 6),
            (box.x + tw + 4, box.y - 1),
            (255, 255, 255),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (box.x + 1, box.y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
        )
    return annotated


# -- Step 6: Vision model annotation (optional) ----------------------------


def vision_annotate(
    img_path: str,
    boxes: list[DetectedBox],
    model: str = "gemini-2.0-flash-lite",
) -> list[DetectedBox]:
    """
    Send numbered annotated image to a vision model to verify/correct labels.
    Requires GOOGLE_API_KEY env var for Gemini, or ANTHROPIC_API_KEY for Claude.
    """
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("  WARN: No GOOGLE_API_KEY set, skipping vision annotation")
        return boxes

    import requests

    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    field_list = "\n".join(
        f"  {b.id}: type={b.box_type}, label='{b.label}'" for b in boxes
    )

    prompt = f"""This is a PDF form with numbered detected form fields.
Each numbered box is a detected form field. I need you to verify and correct the labels.

Current detections:
{field_list}

For each numbered field in the image:
1. Confirm or correct the field type (textfield, checkbox, radio, signature, date)
2. Confirm or correct the label (the text that describes what should go in this field)
3. If I missed any fields, note them

Return JSON array:
[{{"id": 1, "type": "textfield", "label": "Company name"}}, ...]
Only return the JSON, no other text."""

    resp = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"Content-Type": "application/json"},
        params={"key": api_key},
        json={
            "contents": [
                {
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": img_b64,
                            }
                        },
                        {"text": prompt},
                    ]
                }
            ]
        },
        timeout=60,
    )
    resp.raise_for_status()
    result = resp.json()

    # Parse response
    text = result["candidates"][0]["content"]["parts"][0]["text"]
    # Strip markdown code fences if present
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        corrections = json.loads(text)
        corrections_map = {c["id"]: c for c in corrections}
        for box in boxes:
            if box.id in corrections_map:
                c = corrections_map[box.id]
                box.box_type = c.get("type", box.box_type)
                box.label = c.get("label", box.label)
                box.confidence = 0.9
        print(f"  Vision model corrected {len(corrections)} fields")
    except (json.JSONDecodeError, KeyError) as e:
        print(f"  WARN: Could not parse vision response: {e}")
        print(f"  Raw: {text[:500]}")

    return boxes
