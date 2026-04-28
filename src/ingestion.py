"""
Phase 1 - PDF Ingestion Pipeline
DHL Group 2024 Sustainability Report

Handles:
- Text extraction from landscape slide-deck PDFs
- Smart chunking (slide-aware: one chunk per slide/page)
- Metadata tagging per chunk (page number, section title)
- Noise cleaning (removes footers, page numbers, artifacts)
"""

import re
import json
from pathlib import Path
import pdfplumber
from fitz import open as fitz_open

# ── Config ────────────────────────────────────────────────────────────────────

PDF_PATH    = Path("/content/drive/MyDrive/dhl-dspy-assistant/data/DHL-Group_2024-Progress-Report-on-Sustainability.pdf")
OUTPUT_PATH = Path("/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json")

# We merge pages that are too short (< MIN_WORDS) with the next one
MIN_WORDS   = 30
MAX_WORDS   = 400   #  don't split mid-sentence for slides


# ── Helpers ───────────────────────────────────────────────────────────────────

# Patterns that indicate noise in slide-deck PDFs
NOISE_PATTERNS = [
    r"^\d+$",                          # lone page numbers
    r"^[©®™].*",                       # copyright lines
    r"^\s*$",                          # blank lines
    r"^1\)\s.*",                       # footnote lines starting with "1)"
    r"^\d+\)\s.*",                     # footnotes starting with "N)"
]

NOISE_RE = re.compile("|".join(NOISE_PATTERNS), re.MULTILINE)


def clean_text(raw: str) -> str:
    """Remove noise lines and normalise whitespace."""
    lines = raw.splitlines()
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if NOISE_RE.match(stripped):
            continue
        cleaned.append(stripped)
    return " ".join(cleaned)


def extract_section_title(text: str) -> str:
    """
    Heuristic: the first ALL-CAPS line on a slide is usually the section header.
    Falls back to first non-empty line.
    """
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.isupper() and len(line) > 4:
            return line.title()          # convert UPPER to Title Case
    # fallback: first line
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[0][:80] if lines else "Unknown"


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_pages(pdf_path: Path) -> list[dict]:
    """
    Extract text from every page using PyMuPDF.
    Returns list of {page_num, raw_text}.
    """
    doc = fitz_open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc):
        raw = page.get_text("text")
        pages.append({
            "page_num": i + 1,
            "raw_text": raw,
        })
    doc.close()
    return pages


def build_chunks(pages: list[dict]) -> list[dict]:
    """
    Slide-aware chunking strategy:
    - Each page = one chunk 
    - Pages with < MIN_WORDS get merged with the next page
    - Clean text and extract metadata per chunk
    """
    chunks = []
    buffer_pages = []
    buffer_text  = ""

    for page in pages:
        cleaned = clean_text(page["raw_text"])
        word_count = len(cleaned.split())

        buffer_pages.append(page["page_num"])
        buffer_text += " " + cleaned

        # Flush buffer when we have enough content
        if word_count >= MIN_WORDS:
            final_text = buffer_text.strip()
            if final_text:
                chunks.append({
                    "chunk_id"    : f"chunk_{buffer_pages[0]:03d}",
                    "page_nums"   : buffer_pages.copy(),
                    "section"     : extract_section_title(final_text),
                    "text"        : final_text,
                    "word_count"  : len(final_text.split()),
                })
            buffer_pages = []
            buffer_text  = ""

    # flush any remaining buffer
    if buffer_text.strip():
        chunks.append({
            "chunk_id"  : f"chunk_{buffer_pages[0]:03d}",
            "page_nums" : buffer_pages,
            "section"   : extract_section_title(buffer_text),
            "text"      : buffer_text.strip(),
            "word_count": len(buffer_text.split()),
        })

    return chunks


# ── Main ──────────────────────────────────────────────────────────────────────

def run_ingestion(pdf_path: Path = PDF_PATH,
                  output_path: Path = OUTPUT_PATH,
                  verbose: bool = True) -> list[dict]:
    """
    Full ingestion pipeline. 
    Returns list of chunk dicts and saves to JSON.
    """
    if verbose:
        print(f" Loading PDF: {pdf_path}")

    pages  = extract_pages(pdf_path)
    chunks = build_chunks(pages)

    if verbose:
        word_counts = [c["word_count"] for c in chunks]
        print(f" Extracted {len(pages)} pages → {len(chunks)} chunks")
        print(f"  Words per chunk — min: {min(word_counts)}, "
              f"max: {max(word_counts)}, "
              f"avg: {sum(word_counts)//len(word_counts)}")
        print(f"\n Sample chunks:")
        for c in chunks[:3]:
            print(f"   [{c['chunk_id']}] pages={c['page_nums']} "
                  f"section='{c['section']}' words={c['word_count']}")
            print(f"   Preview: {c['text'][:120]}...\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f" Chunks saved to: {output_path}")

    return chunks


if __name__ == "__main__":
    run_ingestion()
