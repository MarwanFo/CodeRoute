"""FAISS passage retriever and prompt-injection-safe context formatter (F6 / C11).

Owner: Marwan (Semaine 4)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.rag.indexer import DEFAULT_EMBEDDING_MODEL, RAG_INDEX_DIR


@dataclass(frozen=True)
class RetrievedPassage:
    """Single retrieved rule passage with similarity score and citation metadata (F6, F7)."""

    rank: int
    score: float
    chunk_id: str
    doc_id: str
    title: str
    organization: str
    publication_date: str
    page_or_section: str
    url: str
    text: str

    def format_citation(self) -> str:
        return f"{self.title} ({self.organization}, {self.publication_date}, {self.page_or_section})"


class RuleRetriever:
    """Loads the persisted FAISS index and retrieves top-k relevant Highway Code passages."""

    def __init__(
        self,
        index_dir: Path = RAG_INDEX_DIR,
        model_name: str | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        meta_path = self.index_dir / "index_meta.json"
        index_path = self.index_dir / "faiss.index"
        chunks_path = self.index_dir / "chunks.jsonl"

        if not (index_path.exists() and chunks_path.exists()):
            raise FileNotFoundError(
                f"Index RAG introuvable dans {self.index_dir}. "
                "Lancez `python scripts/build_rag_index.py` pour indexer le corpus."
            )

        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.model_name = model_name or self.meta.get("embedding_model", DEFAULT_EMBEDDING_MODEL)
        self.index = faiss.read_index(str(index_path))
        self.chunks = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.encoder = SentenceTransformer(self.model_name)

    def search(self, query: str, top_k: int = 5) -> List[RetrievedPassage]:
        """Search the indexed Moroccan Highway Code / NARSA corpus for `query` (F6)."""
        clean_q = (query or "").strip()
        if not clean_q:
            return []

        k = max(1, min(int(top_k), len(self.chunks)))
        q_emb = self.encoder.encode(
            [f"query: {clean_q}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores, indices = self.index.search(np.asarray(q_emb, dtype=np.float32), k)

        results: List[RetrievedPassage] = []
        for rank, (score, idx) in enumerate(zip(scores[0].tolist(), indices[0].tolist()), start=1):
            if idx < 0 or idx >= len(self.chunks):
                continue
            c = self.chunks[idx]
            results.append(
                RetrievedPassage(
                    rank=rank,
                    score=float(score),
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    title=c["title"],
                    organization=c["organization"],
                    publication_date=c["publication_date"],
                    page_or_section=c["page_or_section"],
                    url=c["url"],
                    text=c["text"],
                )
            )
        return results


def format_passages_as_untrusted_context(passages: List[RetrievedPassage]) -> str:
    """Wrap retrieved passages in explicit XML tags to prevent prompt injection (C11)."""
    blocks = []
    for p in passages:
        blocks.append(
            f'<source_passage rank="{p.rank}" doc_id="{p.doc_id}" title="{p.title}" '
            f'org="{p.organization}" date="{p.publication_date}" ref="{p.page_or_section}">\n'
            f"{p.text}\n"
            f"</source_passage>"
        )
    return "\n\n".join(blocks)
