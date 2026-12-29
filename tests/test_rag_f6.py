"""Automated tests for Marwan's Semaine 4 RAG deliverables (F6 & C6 & C11)."""

from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR
from src.rag.indexer import RAG_CORPUS_DIR, RAG_INDEX_DIR, load_inventories
from src.rag.retriever import RuleRetriever, format_passages_as_untrusted_context


def test_c6_marwan_inventory_has_ten_valid_official_documents():
    """C6: Marwan must have >= 10 inventoried official documents with title, org, date, URL, and file."""
    inv_path = RAG_CORPUS_DIR / "inventory_marwan.csv"
    assert inv_path.exists()
    df = pd.read_csv(inv_path)
    assert len(df) >= 10

    for row in df.to_dict(orient="records"):
        assert row["title"] and len(str(row["title"]).strip()) > 5
        assert "NARSA" in str(row["organization"]) or len(str(row["organization"]).strip()) > 3
        assert len(str(row["publication_date"]).strip()) >= 4
        assert str(row["url"]).startswith("https://")
        doc_file = RAG_CORPUS_DIR / str(row["local_file"])
        assert doc_file.exists(), f"Missing corpus file: {doc_file}"
        assert doc_file.stat().st_size > 500


def test_f6_faiss_index_exists_and_retrieves_relevant_passages():
    """F6: FAISS index must exist and return inspectable passages with full citation metadata."""
    assert (RAG_INDEX_DIR / "faiss.index").exists()
    assert (RAG_INDEX_DIR / "chunks.jsonl").exists()

    retriever = RuleRetriever()
    passages = retriever.search("Quelle est la différence entre un carrefour à sens giratoire et un rond-point ?", top_k=3)
    assert len(passages) == 3
    assert passages[0].score >= passages[1].score >= passages[2].score
    # Top result must come from the roundabout/giratoire official NARSA docs
    combined_titles = " ".join(p.title.lower() for p in passages)
    assert "giratoire" in combined_titles or "rond-point" in combined_titles
    for p in passages:
        assert p.title and p.organization and p.publication_date and p.page_or_section and p.text


def test_c11_untrusted_context_wrapping_delimiters():
    """C11: Retrieved passages must be wrapped in explicit XML delimiters to prevent prompt injection."""
    retriever = RuleRetriever()
    passages = retriever.search("règles de dépassement sur autoroute", top_k=2)
    ctx = format_passages_as_untrusted_context(passages)
    assert "<source_passage " in ctx and "</source_passage>" in ctx
    assert len(load_inventories()) >= 10
