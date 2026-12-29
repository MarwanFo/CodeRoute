"""RAG corpus loader, section/page chunker, and FAISS index builder (F6 / C6).

Owner: Marwan (Semaine 4)
Reads all `data/rag_corpus/inventory*.csv` files, extracts text with exact page or section
references, embeds with `intfloat/multilingual-e5-small`, and writes a FAISS cosine index
to `data/rag_index/`.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import faiss
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import DATA_DIR, PROJECT_ROOT

RAG_CORPUS_DIR = DATA_DIR / "rag_corpus"
RAG_INDEX_DIR = DATA_DIR / "rag_index"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


@dataclass
class DocumentChunk:
    """Single indexed text chunk with full citation metadata (F6, F7, C6)."""

    chunk_id: str
    doc_id: str
    title: str
    organization: str
    publication_date: str
    page_or_section: str
    url: str
    owner: str
    text: str


def load_inventories(corpus_dir: Path = RAG_CORPUS_DIR) -> List[dict]:
    """Load and merge all inventory*.csv files in `corpus_dir`."""
    rows: List[dict] = []
    seen_ids: set[str] = set()
    for csv_path in sorted(corpus_dir.glob("inventory*.csv")):
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                doc_id = (row.get("doc_id") or "").strip()
                if not doc_id or doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)
                rows.append({k: (v or "").strip() for k, v in row.items()})
    return rows


def _chunk_text(text: str, max_chars: int = 650, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks respecting sentence/paragraph boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            # Prefer breaking on sentence boundary or space
            split_at = max(cleaned.rfind(". ", start, end), cleaned.rfind(" ", start, end))
            if split_at > start + max_chars // 2:
                end = split_at + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_document_chunks(doc_row: dict, corpus_dir: Path = RAG_CORPUS_DIR) -> List[DocumentChunk]:
    """Extract page-level (PDF) or section-level (Markdown/TXT) chunks from one document."""
    local_file = doc_row.get("local_file", "")
    file_path = corpus_dir / local_file
    if not file_path.exists():
        raise FileNotFoundError(f"Document file not found for {doc_row.get('doc_id')}: {file_path}")

    doc_id = doc_row["doc_id"]
    chunks: List[DocumentChunk] = []
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        with fitz.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()
                if not page_text:
                    continue
                for sub_i, piece in enumerate(_chunk_text(page_text), start=1):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{doc_id}_p{page_idx}_c{sub_i}",
                            doc_id=doc_id,
                            title=doc_row["title"],
                            organization=doc_row["organization"],
                            publication_date=doc_row["publication_date"],
                            page_or_section=f"Page {page_idx}",
                            url=doc_row["url"],
                            owner=doc_row.get("owner", ""),
                            text=piece,
                        )
                    )
    else:
        raw_text = file_path.read_text(encoding="utf-8")
        # Split Markdown by ## or ### headings to preserve exact section references
        sections: list[tuple[str, str]] = []
        current_heading = "Introduction"
        buffer: list[str] = []
        for line in raw_text.splitlines():
            m = re.match(r"^#{1,3}\s+(.*)$", line.strip())
            if m:
                if buffer:
                    sections.append((current_heading, "\n".join(buffer)))
                    buffer = []
                current_heading = m.group(1).strip()
            else:
                buffer.append(line)
        if buffer:
            sections.append((current_heading, "\n".join(buffer)))

        sec_idx = 0
        for heading, body in sections:
            body_clean = body.strip()
            if len(body_clean) < 30:
                continue
            sec_idx += 1
            for sub_i, piece in enumerate(_chunk_text(body_clean), start=1):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}_s{sec_idx}_c{sub_i}",
                        doc_id=doc_id,
                        title=doc_row["title"],
                        organization=doc_row["organization"],
                        publication_date=doc_row["publication_date"],
                        page_or_section=f"Section : {heading}",
                        url=doc_row["url"],
                        owner=doc_row.get("owner", ""),
                        text=piece,
                    )
                )

    return chunks


def build_faiss_index(
    corpus_dir: Path = RAG_CORPUS_DIR,
    index_dir: Path = RAG_INDEX_DIR,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> dict:
    """Build and persist a FAISS cosine-similarity index for all inventoried RAG documents."""
    inventory = load_inventories(corpus_dir)
    if not inventory:
        raise RuntimeError(f"No documents found in {corpus_dir}/inventory*.csv")

    all_chunks: List[DocumentChunk] = []
    for row in inventory:
        all_chunks.extend(extract_document_chunks(row, corpus_dir=corpus_dir))

    if not all_chunks:
        raise RuntimeError("No text chunks extracted from the RAG corpus.")

    encoder = SentenceTransformer(model_name)
    # E5 models require "passage: " prefix for indexed passages
    texts = [f"passage: {c.title} — {c.page_or_section}. {c.text}" for c in all_chunks]
    embeddings = encoder.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    emb_f32 = np.asarray(embeddings, dtype=np.float32)

    dim = emb_f32.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb_f32)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "faiss.index"))
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    meta = {
        "embedding_model": model_name,
        "embedding_dim": int(dim),
        "num_documents": len(inventory),
        "num_chunks": len(all_chunks),
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_dir": str(corpus_dir.relative_to(PROJECT_ROOT).as_posix()) if corpus_dir.is_relative_to(PROJECT_ROOT) else str(corpus_dir),
    }
    (index_dir / "index_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
