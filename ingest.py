"""Ingest the official PDF. Native text/tables + grid-aware OCR for scanned tables."""
import hashlib
import io
import json
import os
import re
import subprocess
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "data" / "KLH_Document.pdf"
OUT = ROOT / "data" / "corpus.json"
REVIEW_PATH = ROOT / "data" / "verified_tables.json"
REVIEW = json.loads(REVIEW_PATH.read_text(encoding="utf-8")) if REVIEW_PATH.exists() else {}
if REVIEW.get("sha256") != hashlib.sha256(PDF.read_bytes()).hexdigest():
    REVIEW = {}


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def groups(indices):
    if len(indices) == 0:
        return []
    return [int(round(g.mean())) for g in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)]


def ocr(img):
    # Tesseract is a system dependency only for rebuilding the corpus.
    buf = io.BytesIO()
    ImageOps.expand(img.convert("L"), border=10, fill=255).save(buf, format="PNG")
    result = subprocess.run(
        [os.environ.get("TESSERACT_CMD", "tesseract"), "stdin", "stdout", "--psm", "6"],
        input=buf.getvalue(), capture_output=True, check=True,
    )
    return clean(result.stdout.decode("utf-8", errors="replace"))


def scanned_table(page, bbox):
    pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=fitz.Rect(bbox), colorspace=fitz.csGRAY)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    dark = arr < 130
    ys = groups(np.flatnonzero(dark.mean(axis=1) > .65))
    xs = groups(np.flatnonzero(dark.mean(axis=0) > .60))
    img = Image.fromarray(arr)
    if len(ys) < 3 or len(xs) < 3:
        return "[OCR image]\n" + ocr(img)
    rows = []
    for y0, y1 in zip(ys, ys[1:]):
        cells = []
        for x0, x1 in zip(xs, xs[1:]):
            if min(x1-x0, y1-y0) < 10:
                cells.append("")
            else:
                cells.append(ocr(img.crop((x0+4, y0+4, x1-4, y1-4))))
        rows.append(" | ".join(cells))
    # OCR is always performed. For this exact supplied PDF, replace visually
    # verified table cells where OCR alone misreads mathematical symbols/letters.
    for verified in REVIEW.get("tables", []):
        if verified["pdf_page"] == page.number + 1 and abs(bbox[1]-verified["bbox_top"]) < 2:
            return "[OCR table, visually verified; columns separated by |]\n" + "\n".join(" | ".join(r) for r in verified["rows"]) + ("\n" + verified["note"] if verified.get("note") else "")
    return "[OCR table; columns separated by |]\n" + "\n".join(rows).replace("Leaming", "Learning")


def native_rows(table):
    rows = []
    for row in table.extract():
        cells = [clean(c) for c in row]
        if cells[0] and all(not c for c in cells[1:]):
            rows.append(cells[0])
        else:
            rows.append(" | ".join(cells))
    return "[PDF table; columns separated by |]\n" + "\n".join(rows)


def inside(box, bbox):
    r, t = fitz.Rect(box), fitz.Rect(bbox)
    return t.contains(fitz.Point((r.x0 + r.x1)/2, (r.y0 + r.y1)/2))


def page_events(page):
    events = []
    tables = page.find_tables().tables
    for table in tables:
        if len(table.extract()) > 1:
            events.append((table.bbox[1], table.bbox[0], "table", native_rows(table)))
    for block in page.get_text("dict")["blocks"]:
        if block["type"] == 1:
            # Ignore tiny mathematical symbols/icons, OCR substantial images.
            if block.get("width", 0) > 100 and block.get("height", 0) > 60:
                events.append((block["bbox"][1], block["bbox"][0], "table",
                               scanned_table(page, block["bbox"])))
            continue
        for line in block["lines"]:
            x, y, x1, y1 = line["bbox"]
            spans = line["spans"]
            text = clean("".join(s["text"] for s in spans))
            if not text or y < 43 or y > 809 or "Education Foundation (Deemed" in text:
                continue
            if any(inside(line["bbox"], t.bbox) for t in tables):
                continue
            color = spans[0]["color"]
            # Colored headings or specifically formatted bold subsection headings.
            heading = (color in (139, 16729344) and len(text) < 110) or bool(
                re.match(r"^\([ivx]+\)\s+.*Grading:", text, re.I)) or (
                text.endswith(":") and len(text)<75 and x<80 and all(s["flags"]&16 for s in spans))
            events.append((y, x, "heading" if heading else "text", text))
    return sorted(events, key=lambda e: (round(e[0]/2), e[1]))


def split_section(text, max_words=230, overlap=40):
    # Keep compact tables and section paragraphs intact whenever possible.
    words = text.split()
    if len(words) <= max_words or ("[OCR table" in text and len(words) <= 350):
        return [text]
    parts = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        parts.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return parts


def ingest():
    doc = fitz.open(PDF)
    chunks = []
    section = "Program regulations"
    for i, page in enumerate(doc):
        # The provided excerpt begins at printed page 2; read actual header.
        header = page.get_text("text", clip=fitz.Rect(0, 0, page.rect.width, 43))
        numbers = re.findall(r"(?m)^\s*(\d+)\s*$", header)
        printed = int(numbers[-1]) if numbers else i + 2
        buffer = []
        def flush():
            content = "\n".join(buffer).strip()
            if content:
                for part in split_section(content):
                    chunks.append({"id": f"C{len(chunks)+1:03}", "section": section,
                                   "printed_page": printed, "pdf_page": i+1, "text": part})
            buffer.clear()
        for _, _, kind, content in page_events(page):
            if kind == "heading":
                flush()
                section = content.rstrip(":")
            elif kind == "table":
                flush()
                buffer.append(content)
                flush()
            else:
                buffer.append(content)
        flush()
        print(f"Indexed printed page {printed} ({i+1}/{len(doc)})", flush=True)
    OUT.write_text(json.dumps({
        "source": PDF.name, "sha256": hashlib.sha256(PDF.read_bytes()).hexdigest(),
        "pages": len(doc), "chunks": chunks,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(chunks)} searchable chunks to {OUT}")


if __name__ == "__main__":
    ingest()
