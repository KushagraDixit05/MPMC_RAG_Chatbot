"""
classify_pages.py — Hybrid PDF Page Classifier (Native + Scanned)
===================================================================
For native PDFs  → uses text/vector structure analysis (fast)
For scanned PDFs → renders each page as image and uses horizontal
                   projection profile analysis (CV-based, no API needed)

Usage:
    python classify_pages.py                          # all PDFs in folder
    python classify_pages.py --pdf MODULE-3.pdf       # single file
    python classify_pages.py --verbose                # per-page detail
    python classify_pages.py --output-json out.json   # save results
"""

import argparse, json, sys
from pathlib import Path

import fitz          # PyMuPDF
import numpy as np

# ── Thresholds ────────────────────────────────────────────────────────────────
# Image-based (scanned) thresholds
INK_MIN          = 0.005   # below this → blank page, skip
INK_TEXT_LOW     = 0.04    # ink fraction lower bound for text pages
INK_TEXT_HIGH    = 0.32    # ink fraction upper bound for text pages
PEAK_MIN_TEXT    = 8       # min horizontal peaks to call a page "text"
CV_MAX_TEXT      = 0.55    # max coefficient-of-variation of line spacing for text

# Native PDF thresholds (structural)
NATIVE_TEXT_CHARS    = 200
NATIVE_IMAGE_THR     = 1
NATIVE_DRAWING_THR   = 25

# Render scale for scanned pages (0.75 ≈ 54 dpi — fast but enough for analysis)
RENDER_SCALE = 0.75


# ── Image analysis ────────────────────────────────────────────────────────────

def render_page_gray(page):
    """Render a PDF page to a grayscale numpy array."""
    mat = fitz.Matrix(RENDER_SCALE, RENDER_SCALE)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    return arr


def classify_scanned_page(gray):
    """
    Classify a grayscale page image using horizontal projection profile.

    TEXT signals:
      - Moderate ink density (text fills 4-32% of page)
      - Many regularly-spaced horizontal peaks (text lines)

    DIAGRAM signals:
      - Very sparse ink (lots of whitespace in block/circuit diagrams)
      - Few or irregularly-spaced horizontal peaks
    """
    binary       = (gray < 180).astype(np.float32)   # 1 = dark ink
    ink_fraction = binary.mean()

    # Blank page → treat as text (don't waste credits)
    if ink_fraction < INK_MIN:
        return {"type": "text", "ink": ink_fraction, "peaks": 0, "cv": 0,
                "reasons": ["blank page"]}

    # Horizontal projection profile
    row_sums = binary.sum(axis=1)
    k        = max(3, gray.shape[0] // 80)
    smoothed = np.convolve(row_sums, np.ones(k) / k, mode="same")

    # Peak detection (local maxima above 15% of max)
    threshold = smoothed.max() * 0.15
    d         = np.diff(smoothed)
    peaks     = np.where((d[:-1] > 0) & (d[1:] <= 0) & (smoothed[1:-1] > threshold))[0]
    n_peaks   = len(peaks)

    cv = 0.0
    if n_peaks >= 3:
        spacings = np.diff(peaks).astype(float)
        cv = float(np.std(spacings) / (np.mean(spacings) + 1e-6))

    # Decision
    reasons    = []
    is_diagram = False

    if ink_fraction < INK_TEXT_LOW:
        is_diagram = True
        reasons.append(f"sparse ink ({ink_fraction:.1%}) → lots of whitespace")

    if n_peaks < PEAK_MIN_TEXT:
        is_diagram = True
        reasons.append(f"too few text lines detected ({n_peaks} peaks)")

    if cv > CV_MAX_TEXT and n_peaks < 15:
        is_diagram = True
        reasons.append(f"irregular line spacing (cv={cv:.2f})")

    if not is_diagram:
        reasons.append(f"regular text (ink={ink_fraction:.1%}, peaks={n_peaks}, cv={cv:.2f})")

    return {"type": "diagram" if is_diagram else "text",
            "ink": ink_fraction, "peaks": n_peaks, "cv": cv, "reasons": reasons}


# ── Native PDF analysis ────────────────────────────────────────────────────────

def classify_native_page(page):
    """Classify a page that has a real text/vector layer."""
    chars    = len(page.get_text("text").strip())
    images   = len(page.get_images(full=False))
    drawings = len(page.get_drawings())
    reasons  = []
    is_diag  = False

    if images >= NATIVE_IMAGE_THR:
        is_diag = True; reasons.append(f"{images} embedded image(s)")
    if drawings >= NATIVE_DRAWING_THR and chars < 600:
        is_diag = True; reasons.append(f"{drawings} vector paths + sparse text")
    if chars < NATIVE_TEXT_CHARS and (images > 0 or drawings > 8):
        is_diag = True; reasons.append(f"sparse text ({chars} chars)")
    if not is_diag:
        reasons.append(f"native text ({chars} chars)")

    return {"type": "diagram" if is_diag else "text",
            "chars": chars, "images": images, "drawings": drawings, "reasons": reasons}


# ── Per-page dispatcher ────────────────────────────────────────────────────────

def classify_page(page):
    """Auto-detect native vs scanned and route to correct classifier."""
    chars = len(page.get_text("text").strip())
    if chars >= 80:
        result = classify_native_page(page)
        result["mode"] = "native"
    else:
        gray   = render_page_gray(page)
        result = classify_scanned_page(gray)
        result["mode"] = "scanned"
    return result


# ── Range string ──────────────────────────────────────────────────────────────

def to_range_string(pages):
    if not pages:
        return ""
    pages = sorted(pages)
    ranges, s, e = [], pages[0], pages[0]
    for p in pages[1:]:
        if p == e + 1:
            e = p
        else:
            ranges.append(str(s) if s == e else f"{s}-{e}")
            s = e = p
    ranges.append(str(s) if s == e else f"{s}-{e}")
    return ",".join(ranges)


# ── Per-PDF classification ────────────────────────────────────────────────────

def classify_pdf(pdf_path, verbose):
    doc   = fitz.open(str(pdf_path))
    total = doc.page_count
    text_pages, diagram_pages = [], []

    print(f"\n{'═'*62}")
    print(f"  📖  {pdf_path.name}  ({total} pages)")
    print(f"{'═'*62}")

    for i in range(total):
        result   = classify_page(doc[i])
        page_num = i + 1
        (diagram_pages if result["type"] == "diagram" else text_pages).append(page_num)

        if verbose:
            icon  = "🖼️  DIAGRAM" if result["type"] == "diagram" else "📝  text   "
            mode  = result.get("mode", "")
            rsn   = ", ".join(result.get("reasons", []))
            print(f"  p{page_num:>4}  {icon}  [{mode}]  {rsn}")

    doc.close()
    t_str = to_range_string(text_pages)
    d_str = to_range_string(diagram_pages)

    print(f"\n  📊  Text: {len(text_pages)} pages  |  Diagram: {len(diagram_pages)} pages")
    print(f"\n  ✂️   Paste into ingest.py (for this PDF):")
    print(f'      TEXT_PAGES    = "{t_str}"')
    print(f'      DIAGRAM_PAGES = "{d_str}"')

    return {"file": pdf_path.name, "total": total,
            "text_pages": text_pages, "diagram_pages": diagram_pages,
            "text_string": t_str, "diagram_string": d_str}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Classify PDF pages: text vs diagram")
    ap.add_argument("--pdf",          type=str, help="Single PDF to classify")
    ap.add_argument("--verbose", "-v",action="store_true", help="Per-page detail")
    ap.add_argument("--output-json",  type=str, help="Save results to JSON file")
    args = ap.parse_args()

    root = Path(__file__).parent
    pdfs = [Path(args.pdf)] if args.pdf else sorted(root.glob("*.pdf"))

    if not pdfs:
        print("❌  No PDFs found in project root."); sys.exit(1)

    print(f"\n🔍  Classifying {len(pdfs)} PDF(s) — scanned pages use image analysis")

    results = [classify_pdf(p, args.verbose) for p in pdfs]

    t_total = sum(len(r["text_pages"])    for r in results)
    d_total = sum(len(r["diagram_pages"]) for r in results)

    print(f"\n{'═'*62}")
    print(f"  ✅  Done")
    print(f"      Total text pages    : {t_total}  (~{t_total} standard credits)")
    print(f"      Total diagram pages : {d_total}  (~{d_total*5} premium credits)")
    print(f"      Est. total credits  : ~{t_total + d_total*5} / 10,000")
    print(f"{'═'*62}\n")

    if args.output_json:
        out = root / args.output_json
        out.write_text(json.dumps(results, indent=2))
        print(f"💾  Saved to {out}\n")


if __name__ == "__main__":
    main()
