"""Modelo de recuperación y búsqueda híbrida."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

import numpy as np

from .indexing import Index, index_query


STOPWORDS = {
    "de", "la", "el", "los", "las", "un", "una", "unos", "unas", "y", "o",
    "en", "sobre", "por", "para", "con", "que", "del", "al", "lo", "se", "su",
    "the", "and", "for", "with", "from", "this", "that", "are", "was", "has",
    "have", "not", "you", "your", "about", "into", "news", "latest",
}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calcula similitud coseno entre un vector y una matriz."""
    a_norm = a / (np.linalg.norm(a) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return (b_norm @ a_norm.T).flatten()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokens(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ0-9]+", normalize(text))
        if len(t) > 2 and t not in STOPWORDS
    }


def lexical_score(query: str, doc: Dict[str, str]) -> float:
    """Mide solapamiento directo entre consulta y documento."""
    q_terms = tokens(query)
    if not q_terms:
        return 0.0
    text = f"{doc.get('title', '')} {doc.get('content', '')}"
    d_terms = tokens(text)
    return len(q_terms & d_terms) / len(q_terms)


def hybrid_search(
    index: Index,
    corpus: Dict[str, Dict[str, str]],
    query: str,
    k: int = 5,
    web_ids: set[str] | None = None,
) -> List[Tuple[str, float]]:
    """Busca combinando LSI, coincidencia léxica y un pequeño bono web.

    El bono sólo se usa cuando se acaba de activar la búsqueda externa,
    para que los artículos encontrados aparezcan en la demostración y no
    queden enterrados por documentos locales irrelevantes.
    """
    _, q_lsi = index_query(query, index)
    sims = cosine_similarity(q_lsi, index.lsi_matrix)
    web_ids = web_ids or set()

    scored: List[Tuple[str, float]] = []
    for i, doc_id in enumerate(index.doc_ids):
        doc = corpus.get(doc_id, {})
        lsi = max(0.0, float(sims[i]))
        lex = lexical_score(query, doc)
        web_bonus = 0.15 if doc_id in web_ids else 0.0
        score = 0.55 * lsi + 0.40 * lex + web_bonus
        scored.append((doc_id, round(score, 6)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


class RetrievalModel:
    """Recuperador basado en LSI."""

    def __init__(self, index: Index) -> None:
        self.index = index

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        _, q_lsi = index_query(query, self.index)
        sims = cosine_similarity(q_lsi, self.index.lsi_matrix)
        order = np.argsort(-sims)[:k]
        return [(self.index.doc_ids[i], float(sims[i])) for i in order]
