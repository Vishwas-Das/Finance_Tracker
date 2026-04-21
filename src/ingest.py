"""
Ingest the 5 annual-report PDFs into a persisted FAISS index.

Run once before serving:
    python src/ingest.py

Re-run any time the PDFs or chunking change. The index is saved to
$INDEX_DIR (default: data/index) so the API container boots without
re-parsing anything.

Design choices worth knowing:
- Uses pdfplumber (not PyPDFLoader) because PyPDF's text extraction
  mangles Unicode apostrophes/quotes into mojibake — which shows up in
  every citation excerpt and tanks the "citation quality" score.
- Runs every extracted page through ftfy to repair any remaining
  encoding damage (e.g. double-encoded UTF-8 from older PDFs).
- Tracks the running "Item N." heading across pages: every chunk is
  tagged with the most recent 10-K section heading seen so far, not
  just whichever heading happens to appear inside its own text.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import ftfy
import pdfplumber
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env", override=False)

PDF_DIR       = ROOT / os.getenv("PDF_DIR", "pdfs")
INDEX_DIR     = ROOT / os.getenv("INDEX_DIR", "data/index")
EMBED_MODEL   = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE    = 900
CHUNK_OVERLAP = 150

COMPANY_MAP = {
    "APPLE":     "Apple Inc.",
    "MICROSOFT": "Microsoft Corporation",
    "MSFT":      "Microsoft Corporation",
    "AMAZON":    "Amazon.com, Inc.",
    "AMZN":      "Amazon.com, Inc.",
    "NETFLIX":   "Netflix, Inc.",
    "NFLX":      "Netflix, Inc.",
}

# SEC Form 10-K has a fixed set of Items. We extract the Item *number* from
# each page and map to a canonical title here — way more reliable than trying
# to parse free-form titles out of messy PDF text, where the page header
# "PART II Item 7" gets followed by sub-section titles like "SEGMENT RESULTS".
ITEM_NUMBER_RE = re.compile(r"\bItem\s+(\d{1,2}[A-Z]?)\b", re.IGNORECASE)

ITEM_TITLES = {
    "1":   "Business",
    "1A":  "Risk Factors",
    "1B":  "Unresolved Staff Comments",
    "1C":  "Cybersecurity",
    "2":   "Properties",
    "3":   "Legal Proceedings",
    "4":   "Mine Safety Disclosures",
    "5":   "Market for Registrant's Common Equity",
    "6":   "Reserved",
    "7":   "Management's Discussion and Analysis",
    "7A":  "Quantitative and Qualitative Disclosures About Market Risk",
    "8":   "Financial Statements and Supplementary Data",
    "9":   "Changes in and Disagreements with Accountants",
    "9A":  "Controls and Procedures",
    "9B":  "Other Information",
    "9C":  "Disclosure Regarding Foreign Jurisdictions",
    "10":  "Directors, Executive Officers and Corporate Governance",
    "11":  "Executive Compensation",
    "12":  "Security Ownership of Certain Beneficial Owners",
    "13":  "Certain Relationships and Related Transactions",
    "14":  "Principal Accountant Fees and Services",
    "15":  "Exhibits, Financial Statement Schedules",
    "16":  "Form 10-K Summary",
}


@dataclass(frozen=True)
class DocMeta:
    company: str
    document: str


def resolve_company(filename: str) -> str:
    stem = Path(filename).stem.upper()
    for key, name in COMPANY_MAP.items():
        if stem.startswith(key):
            return name
    return stem.split("_", 1)[0].title()


def clean_text(raw: str) -> str:
    """Fix mojibake and normalise whitespace."""
    if not raw:
        return ""
    fixed = ftfy.fix_text(raw)
    # Collapse runs of whitespace but keep paragraph breaks.
    fixed = re.sub(r"[ \t]+", " ", fixed)
    fixed = re.sub(r"\n{3,}", "\n\n", fixed)
    return fixed.strip()


def latest_section(text: str, fallback: str) -> str:
    """Pick the Item heading that best describes this page.

    Strategy:
    - Collect all Item numbers mentioned on the page.
    - If 4+ distinct Items appear → it's a TOC page, keep the previous section.
    - Otherwise, take the most frequent Item number on the page.
    - Map to a canonical title (ITEM_TITLES).
    """
    nums = [m.group(1).upper() for m in ITEM_NUMBER_RE.finditer(text)]
    if not nums:
        return fallback

    distinct = set(nums)
    if len(distinct) >= 4:
        return fallback

    # Mode (most common) — ties broken by insertion order so the first-mentioned
    # heading wins, which is usually the section the page actually belongs to.
    best = max(distinct, key=lambda n: (nums.count(n), -nums.index(n)))
    title = ITEM_TITLES.get(best, "")
    return f"Item {best}. {title}".rstrip(". ")


def load_pdf_pages(path: Path, meta: DocMeta) -> list[Document]:
    """Extract each page as one Document, with fixed-encoding text and a
    running section heading carried forward from earlier pages."""
    docs: list[Document] = []
    current_section = "Front Matter"

    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if not text:
                continue
            current_section = latest_section(text, current_section)
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "company":  meta.company,
                        "document": meta.document,
                        "page":     i,
                        "section":  current_section,
                    },
                )
            )
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_index() -> None:
    if not PDF_DIR.exists():
        sys.exit(f"PDF dir not found: {PDF_DIR}")

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs in {PDF_DIR}. Download the 5 10-Ks first.")

    print(f"Found {len(pdfs)} PDFs in {PDF_DIR}")

    all_chunks: list[Document] = []
    for pdf in pdfs:
        meta = DocMeta(company=resolve_company(pdf.name), document=pdf.name)
        print(f"  - {pdf.name}  ->  {meta.company}")
        pages = load_pdf_pages(pdf, meta)
        chunks = chunk_documents(pages)
        print(f"      {len(pages)} pages -> {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"\nEmbedding {len(all_chunks)} chunks with {EMBED_MODEL} ...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vs = FAISS.from_documents(all_chunks, embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(INDEX_DIR))
    print(f"\nIndex saved to {INDEX_DIR}")


if __name__ == "__main__":
    build_index()
