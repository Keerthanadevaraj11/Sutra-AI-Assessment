"""
Type-aware document loader for the NovaTrade knowledge base.

Handles:
  .pdf   — pdfplumber (layout-aware, preserves page numbers)
  .docx  — python-docx with heading-style-aware section chunking
  .eml   — stdlib email module (preserves From/To/Subject metadata)

Returns a list of LangChain Document objects with rich metadata on every chunk.
The .xlsx file is NOT loaded here — it is handled separately by the CSV agent.
"""

from __future__ import annotations
import os
import email
from typing import List

from langchain_core.documents import Document

import config


# ── helpers ───────────────────────────────────────────────────────────────────

def _chunk_text(text: str, chunk_size: int, overlap: int, min_tokens: int) -> List[str]:
    """Split text by paragraphs then merge/split to hit target chunk_size (in rough word count)."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para
        if len(candidate.split()) <= chunk_size:
            current = candidate
        else:
            if current and len(current.split()) >= min_tokens:
                chunks.append(current)
            # If the paragraph itself is larger than chunk_size, split on newline
            if len(para.split()) > chunk_size:
                sentences = para.replace("\n", " ").split(". ")
                sub = ""
                for sent in sentences:
                    candidate2 = (sub + ". " + sent).strip() if sub else sent
                    if len(candidate2.split()) <= chunk_size:
                        sub = candidate2
                    else:
                        if sub and len(sub.split()) >= min_tokens:
                            chunks.append(sub)
                        sub = sent
                if sub and len(sub.split()) >= min_tokens:
                    chunks.append(sub)
                current = ""
            else:
                current = para

    if current and len(current.split()) >= min_tokens:
        chunks.append(current)

    # Apply overlap: prepend tail of previous chunk to each chunk
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_words = chunks[i-1].split()[-overlap:]
            overlapped.append(" ".join(prev_words) + "\n\n" + chunks[i])
        return overlapped

    return chunks


# ── PDF loader ────────────────────────────────────────────────────────────────

def load_pdf(file_path: str) -> List[Document]:
    import pdfplumber

    filename = os.path.basename(file_path)
    display_name = filename.replace("_", " ").replace(".pdf", "").title()
    documents: List[Document] = []
    chunk_idx = 0

    with pdfplumber.open(file_path) as pdf:
        total_pages = len(pdf.pages)
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if not text or not text.strip():
                continue

            raw_chunks = _chunk_text(
                text.strip(),
                chunk_size=config.CHUNK_SIZE,
                overlap=config.CHUNK_OVERLAP,
                min_tokens=config.MIN_CHUNK_TOKENS,
            )
            # Never drop a page that has content
            if not raw_chunks:
                raw_chunks = [text.strip()]

            for chunk in raw_chunks:
                documents.append(Document(
                    page_content=chunk,
                    metadata={
                        "chunk_id":         f"{filename}_chunk_{chunk_idx:03d}",
                        "source_file":      filename,
                        "doc_type":         "sop",
                        "doc_display_name": display_name,
                        "page_number":      page_num,
                        "total_pages":      total_pages,
                        "chunk_index":      chunk_idx,
                    }
                ))
                chunk_idx += 1

    return documents


# ── DOCX loader ───────────────────────────────────────────────────────────────

def load_docx(file_path: str) -> List[Document]:
    from docx import Document as DocxDocument

    filename = os.path.basename(file_path)
    display_name = filename.replace("_", " ").replace(".docx", "").title()

    # Infer doc_type from filename
    if "procurement" in filename.lower():
        doc_type = "policy"
    elif "inventory" in filename.lower():
        doc_type = "process"
    else:
        doc_type = "document"

    docx = DocxDocument(file_path)
    documents: List[Document] = []

    # Walk paragraphs, grouping by heading boundaries
    sections: List[dict] = []
    current_heading = "Introduction"
    current_heading_path = "Introduction"
    current_body: List[str] = []

    heading_styles = {"Heading 1", "Heading 2", "Heading 3", "Heading1", "Heading2", "Heading3"}

    for para in docx.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        style_name = para.style.name if para.style else ""
        is_heading = any(hs in style_name for hs in heading_styles) or style_name.startswith("heading")

        if is_heading:
            if current_body:
                sections.append({
                    "heading": current_heading,
                    "heading_path": current_heading_path,
                    "body": "\n\n".join(current_body),
                })
            current_heading = text
            current_heading_path = text
            current_body = []
        else:
            current_body.append(text)

    if current_body:
        sections.append({
            "heading": current_heading,
            "heading_path": current_heading_path,
            "body": "\n\n".join(current_body),
        })

    chunk_idx = 0
    for section in sections:
        section_text = f"{section['heading']}\n\n{section['body']}"
        raw_chunks = _chunk_text(
            section_text,
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP,
            min_tokens=config.MIN_CHUNK_TOKENS,
        )
        # Fallback: never drop a section that has content
        if not raw_chunks and section['body'].strip():
            raw_chunks = [section_text]
        for chunk in raw_chunks:
            documents.append(Document(
                page_content=chunk,
                metadata={
                    "chunk_id":       f"{filename}_chunk_{chunk_idx:03d}",
                    "source_file":    filename,
                    "doc_type":       doc_type,
                    "doc_display_name": display_name,
                    "section":        section["heading"],
                    "heading_path":   section["heading_path"],
                    "chunk_index":    chunk_idx,
                }
            ))
            chunk_idx += 1

    return documents


# ── EML loader ────────────────────────────────────────────────────────────────

def load_eml(file_path: str) -> List[Document]:
    filename = os.path.basename(file_path)
    display_name = filename.replace("_", " ").replace(".eml", "").title()

    with open(file_path, "r", encoding="utf-8") as f:
        raw = f.read()

    msg = email.message_from_string(raw)
    subject = msg.get("Subject", "")
    sender  = msg.get("From", "")
    date    = msg.get("Date", "")
    to      = msg.get("To", "")

    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                body = part.get_payload(decode=True).decode("utf-8", errors="replace")
                break
    else:
        body = msg.get_payload(decode=False) or ""
        if isinstance(body, bytes):
            body = body.decode("utf-8", errors="replace")

    full_text = (
        f"Email Subject: {subject}\n"
        f"From: {sender}\n"
        f"To: {to}\n"
        f"Date: {date}\n\n"
        f"{body}"
    )

    raw_chunks = _chunk_text(
        full_text,
        chunk_size=config.CHUNK_SIZE,
        overlap=config.CHUNK_OVERLAP,
        min_tokens=config.MIN_CHUNK_TOKENS,
    )

    documents = []
    for idx, chunk in enumerate(raw_chunks):
        documents.append(Document(
            page_content=chunk,
            metadata={
                "chunk_id":       f"{filename}_chunk_{idx:03d}",
                "source_file":    filename,
                "doc_type":       "email",
                "doc_display_name": display_name,
                "email_subject":  subject,
                "email_from":     sender,
                "email_date":     date,
                "chunk_index":    idx,
            }
        ))

    return documents


# ── Schema description chunk for XLSX ────────────────────────────────────────

def load_xlsx_schema_chunk(file_path: str) -> List[Document]:
    """
    Creates a single descriptive chunk for the XLSX so the agent knows
    structured data exists and what questions it can answer.
    The actual data is queried by the CSV agent at runtime.
    """
    import pandas as pd

    filename = os.path.basename(file_path)
    df = pd.read_excel(file_path)

    branches = sorted(df["branch_name"].unique().tolist()) if "branch_name" in df.columns else []
    categories = sorted(df["category"].unique().tolist()) if "category" in df.columns else []

    schema_text = (
        "Structured Data File: branch_inventory_data.xlsx\n\n"
        "This file contains branch-level inventory and sales operational data for NovaTrade Logistics. "
        f"It covers {len(df)} SKU records across {len(branches)} branches.\n\n"
        f"Branches: {', '.join(branches)}\n"
        f"Product Categories: {', '.join(categories)}\n\n"
        "Available Columns:\n"
        "  - branch_name: Name of the logistics branch\n"
        "  - sku_id: Unique SKU identifier\n"
        "  - sku_name: Product name / description\n"
        "  - category: Product category (Electronics, FMCG, Apparel, Industrial, Pharma)\n"
        "  - units_in_stock: Current inventory quantity\n"
        "  - aging_days: Days since the SKU entered the warehouse (inventory aging KPI)\n"
        "  - sales_q1_2025_inr: Total sales revenue in Q1 2025 (in INR)\n"
        "  - reorder_threshold: Minimum stock level before reorder is triggered\n"
        "  - last_reorder_date: Date of last replenishment order\n"
        "  - aging_zone: Inventory aging classification (Green ≤30d, Amber 31–60d, Red 61+d)\n\n"
        "Use this file to answer analytical questions such as:\n"
        "  - Which branch has the highest or lowest sales?\n"
        "  - What is the average inventory aging across branches or categories?\n"
        "  - Show the top N SKUs by aging days.\n"
        "  - How many SKUs are in the Red/Amber/Green zone per branch?\n"
        "  - What is the total inventory value or units per branch?\n"
    )

    return [Document(
        page_content=schema_text,
        metadata={
            "chunk_id":       "branch_inventory_data.xlsx_schema",
            "source_file":    filename,
            "doc_type":       "spreadsheet_schema",
            "doc_display_name": "Branch Inventory Data (Spreadsheet)",
            "chunk_index":    0,
        }
    )]


# ── Main entry point ─────────────────────────────────────────────────────────

def load_all_documents() -> List[Document]:
    """Load and chunk all documents from the documents directory."""
    all_docs: List[Document] = []

    loaders = {
        ".pdf":  load_pdf,
        ".docx": load_docx,
        ".eml":  load_eml,
    }

    doc_dir = config.DOCUMENTS_DIR
    for filename in sorted(os.listdir(doc_dir)):
        ext = os.path.splitext(filename)[1].lower()
        file_path = os.path.join(doc_dir, filename)

        if ext in loaders:
            print(f"  Loading {filename} ...")
            docs = loaders[ext](file_path)
            all_docs.extend(docs)
            print(f"    -> {len(docs)} chunks")
        elif ext == ".xlsx":
            print(f"  Loading schema chunk for {filename} ...")
            docs = load_xlsx_schema_chunk(file_path)
            all_docs.extend(docs)
            print(f"    -> {len(docs)} schema chunk")

    print(f"\nTotal chunks loaded: {len(all_docs)}")
    return all_docs
