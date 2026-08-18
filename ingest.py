"""
ingest.py — Multimodal RAG Ingestion Pipeline (Multi-PDF)
==========================================================
Automatically classifies every page of every PDF in the project root
(using classify_pages.py logic), then routes pages to the correct
LlamaParse parser based on content type.

  Standard parser  (premium_mode=False) → text-heavy pages
  Agentic parser   (premium_mode=True)  → diagram-heavy pages

Cache:
  Results are saved to cache/<pdf>_<type>_<pages>.json after each
  successful API call. Re-running the script skips cached results
  so you are NEVER billed twice for the same pages.
  To force a re-parse, delete the relevant file(s) in cache/.

Usage:
    python ingest.py                       # process all PDFs in folder
    python ingest.py --pdf MODULE-3.pdf    # single PDF
    python ingest.py --dry-run             # classify only, no API calls
    python ingest.py --clear-cache         # delete all cached results
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import nest_asyncio
from dotenv import load_dotenv
from llama_parse import LlamaParse

# Import page classification logic from classify_pages.py
from classify_pages import classify_page, to_range_string

import fitz  # PyMuPDF

# ── Bootstrap ─────────────────────────────────────────────────────────────────
nest_asyncio.apply()
load_dotenv()

LLAMA_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")
if not LLAMA_API_KEY or LLAMA_API_KEY == "your_api_key_here":
    raise ValueError(
        "❌  LLAMA_CLOUD_API_KEY is not set.\n"
        "    Open .env and add your key from https://cloud.llamaindex.ai"
    )

PROJECT_ROOT = Path(__file__).parent
OUTPUT_PATH  = PROJECT_ROOT / "output.md"
CACHE_DIR    = PROJECT_ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)


# ── Parser factory ────────────────────────────────────────────────────────────

STANDARD_INSTRUCTION = (
    "You are parsing a technical textbook on Microprocessors and Microcontrollers. "
    "Extract only the main body text and any data tables present on the page. "
    "STRICTLY IGNORE all page headers, footers, chapter titles that repeat on every "
    "page, and page numbers. "
    "Preserve tables using standard Markdown table syntax (| col | col |). "
    "Output content only — no commentary or preamble."
)

AGENTIC_INSTRUCTION = (
    "You are analyzing pages from a technical textbook on Microprocessors and "
    "Microcontrollers. For every diagram, figure, or schematic on the page: "
    "(1) Identify the diagram type (block diagram, timing diagram, pin configuration, "
    "circuit schematic, memory map, etc.). "
    "(2) Provide a detailed, structured description of all components, signals, buses, "
    "labels, arrows, and connections. "
    "(3) Use the figure title or number as a Markdown heading if present. "
    "(4) Represent any data or truth tables in Markdown table format. "
    "STRICTLY IGNORE page headers, footers, and page numbers."
)


def make_standard_parser(api_key, target_pages):
    return LlamaParse(
        api_key=api_key,
        result_type="markdown",
        premium_mode=False,
        target_pages=target_pages,
        system_prompt=STANDARD_INSTRUCTION,
        verbose=False,
    )


def make_agentic_parser(api_key, target_pages):
    return LlamaParse(
        api_key=api_key,
        result_type="markdown",
        premium_mode=True,
        target_pages=target_pages,
        system_prompt=AGENTIC_INSTRUCTION,
        verbose=False,
    )


# ── Cache helpers ────────────────────────────────────────────────────────────

def _cache_key(pdf_name, parser_type, target_pages):
    """Stable filename key: <pdf_stem>__<type>__<hash of pages>.json"""
    h = hashlib.md5(target_pages.encode()).hexdigest()[:8]
    safe = Path(pdf_name).stem.replace(" ", "_")
    return CACHE_DIR / f"{safe}__{parser_type}__{h}.json"


def load_from_cache(pdf_name, parser_type, target_pages):
    path = _cache_key(pdf_name, parser_type, target_pages)
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        # Reconstruct minimal document-like objects
        from llama_index.core.schema import Document
        return [Document(text=d["text"], metadata=d["metadata"]) for d in raw]
    return None


def save_to_cache(pdf_name, parser_type, target_pages, docs):
    path = _cache_key(pdf_name, parser_type, target_pages)
    data = [{"text": d.text, "metadata": d.metadata} for d in docs]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ── Per-PDF classification ────────────────────────────────────────────────────

def classify_pdf_pages(pdf_path):
    """Return (text_pages, diagram_pages) as range strings for a PDF."""
    doc = fitz.open(str(pdf_path))
    text_pages, diagram_pages = [], []
    for i in range(doc.page_count):
        result = classify_page(doc[i])
        (diagram_pages if result["type"] == "diagram" else text_pages).append(i + 1)
    doc.close()
    return to_range_string(text_pages), to_range_string(diagram_pages)


# ── Per-PDF ingestion ─────────────────────────────────────────────────────────

def ingest_pdf(pdf_path, dry_run=False):
    """Classify, parse, and return all Document objects for one PDF."""
    print(f"\n{'═'*62}")
    print(f"  📖  {pdf_path.name}")
    print(f"{'═'*62}")

    print("  🔍  Classifying pages (local, no credits)...")
    text_str, diagram_str = classify_pdf_pages(pdf_path)

    text_count    = len(text_str.split(","))    if text_str    else 0
    diagram_count = len(diagram_str.split(",")) if diagram_str else 0

    # More accurate count: expand ranges
    def count_pages(range_str):
        if not range_str:
            return 0
        total = 0
        for part in range_str.split(","):
            if "-" in part:
                a, b = part.split("-")
                total += int(b) - int(a) + 1
            else:
                total += 1
        return total

    n_text    = count_pages(text_str)
    n_diagram = count_pages(diagram_str)
    est_credits = n_text + n_diagram * 5

    print(f"  📊  Text pages    : {n_text}  →  {text_str or '(none)'}")
    print(f"  📊  Diagram pages : {n_diagram}  →  {diagram_str or '(none)'}")
    print(f"  💳  Est. credits  : ~{est_credits}")

    if dry_run:
        print("  ⏭️   [dry-run] Skipping API calls.")
        return []

    documents = []

    # ── Standard parser for text pages ──
    if text_str:
        cached = load_from_cache(pdf_path.name, "standard", text_str)
        if cached:
            print(f"\n  ▶  Standard parser — ✅ loaded from cache ({len(cached)} doc(s)), 0 credits used")
            documents.extend(cached)
        else:
            print(f"\n  ▶  Standard parser on {n_text} text page(s)...")
            parser = make_standard_parser(LLAMA_API_KEY, text_str)
            docs   = parser.load_data(str(pdf_path))
            for doc in docs:
                doc.metadata["source_pdf"]  = pdf_path.name
                doc.metadata["parser_type"] = "standard"
            save_to_cache(pdf_path.name, "standard", text_str, docs)
            documents.extend(docs)
            print(f"     ✅ Got {len(docs)} document(s) — saved to cache")

    # ── Agentic parser for diagram pages ──
    if diagram_str:
        cached = load_from_cache(pdf_path.name, "agentic", diagram_str)
        if cached:
            print(f"\n  ▶  Agentic parser  — ✅ loaded from cache ({len(cached)} doc(s)), 0 credits used")
            documents.extend(cached)
        else:
            print(f"\n  ▶  Agentic parser on {n_diagram} diagram page(s)...")
            print(f"     ⏳ Uploading PDF to vision model — this can take 1-3 min, please wait...")
            parser = make_agentic_parser(LLAMA_API_KEY, diagram_str)
            docs   = parser.load_data(str(pdf_path))
            for doc in docs:
                doc.metadata["source_pdf"]  = pdf_path.name
                doc.metadata["parser_type"] = "agentic"
            save_to_cache(pdf_path.name, "agentic", diagram_str, docs)
            documents.extend(docs)
            print(f"     ✅ Got {len(docs)} document(s) — saved to cache")

    return documents


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Multimodal RAG ingestion pipeline")
    ap.add_argument("--pdf",         type=str,  help="Process a single PDF file")
    ap.add_argument("--dry-run",     action="store_true",
                    help="Classify pages only — no LlamaParse API calls")
    ap.add_argument("--clear-cache", action="store_true",
                    help="Delete all cached results and force a fresh re-parse")
    args = ap.parse_args()

    if args.clear_cache:
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        CACHE_DIR.mkdir(exist_ok=True)
        print("🗑️   Cache cleared. All PDFs will be re-parsed on next run.")
        if not args.pdf and not args.dry_run:
            sys.exit(0)

    if args.pdf:
        pdfs = [PROJECT_ROOT / args.pdf]
        if not pdfs[0].exists():
            print(f"❌  File not found: {args.pdf}"); sys.exit(1)
    else:
        pdfs = sorted(PROJECT_ROOT.glob("*.pdf"))
        if not pdfs:
            print("❌  No PDFs found in project root."); sys.exit(1)

    mode_label = "DRY RUN — classification only" if args.dry_run else "LIVE — will consume credits"
    print(f"\n🚀  Multimodal RAG Ingestion Pipeline")
    print(f"    Mode : {mode_label}")
    print(f"    PDFs : {len(pdfs)} file(s) found")

    all_documents = []
    total_credits = 0

    for pdf_path in pdfs:
        docs = ingest_pdf(pdf_path, dry_run=args.dry_run)
        all_documents.extend(docs)

    if args.dry_run:
        print(f"\n{'═'*62}")
        print(f"  ✅  Dry run complete — no credits consumed.")
        print(f"      Run without --dry-run to execute ingestion.")
        print(f"{'═'*62}\n")
        return

    # ── Combine & save ──
    print(f"\n{'═'*62}")
    print(f"  ✅  Ingestion complete!")
    print(f"      Total documents : {len(all_documents)}")

    combined_md = "\n\n---\n\n".join(
        f"<!-- source: {doc.metadata.get('source_pdf','?')} | "
        f"parser: {doc.metadata.get('parser_type','?')} -->\n\n{doc.text}"
        for doc in all_documents
    )

    OUTPUT_PATH.write_text(combined_md, encoding="utf-8")
    print(f"      Combined length : {len(combined_md):,} characters")
    print(f"      Saved to        : {OUTPUT_PATH}")

    # ── Diagram snippet ──
    diagram_docs = [d for d in all_documents if d.metadata.get("parser_type") == "agentic"]
    if diagram_docs:
        print(f"\n{'─'*62}")
        print(f"  📊  DIAGRAM PAGE SNIPPET (first 500 chars):")
        print(f"{'─'*62}")
        print(diagram_docs[0].text[:500])
        print(f"{'─'*62}")

    print(f"\n🎯  Ready for vector store ingestion!\n")


if __name__ == "__main__":
    main()
