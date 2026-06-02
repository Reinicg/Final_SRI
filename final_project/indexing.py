"""
Construcción y consulta de índices para el sistema de búsqueda.

Se generan representaciones TF‑IDF y una reducción semántica mediante
SVD (LSI).  Las funciones permiten crear un índice a partir de una
lista de documentos y transformar nuevas consultas al espacio común.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence, Dict, Tuple, Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

logger = logging.getLogger(__name__)

@dataclass
class Index:
    """Estructura de datos que encapsula las matrices y modelos del índice."""
    tfidf_matrix: np.ndarray
    lsi_matrix: np.ndarray
    vectorizer: TfidfVectorizer
    svd: TruncatedSVD
    doc_ids: List[str]


def build_index(documents: Sequence[Dict[str, Any]], n_components: int = 100) -> Index:
    """Construir representaciones TF–IDF y LSI para un conjunto de documentos.

    Parámetros
    ----------
    documents : sequence[dict]
        Cada documento debe contener al menos los campos ``content`` (texto
        procesado) y ``id`` (identificador del documento).
    n_components : int
        Dimensionalidad del espacio semántico latente.  Valores típicos
        oscilan entre 100 y 300 según el tamaño del corpus.  Un número
        menor de componentes captura los conceptos latentes más
        importantes reduciendo el ruido.

    Devuelve
    -------
    Index
        Objeto que contiene la matriz TF–IDF, la matriz LSI reducida y
        los modelos ajustados de vectorizador y SVD.
    """
    contents = [doc.get("content", "") for doc in documents if doc.get("content", "").strip()]
    doc_ids = [doc.get("id", f"doc_{i}") for i, doc in enumerate(documents) if doc.get("content", "").strip()]
    if not contents:
        raise ValueError("El corpus no tiene documentos con contenido textual suficiente.")

    logger.info("Building TF–IDF matrix for %d documents", len(contents))
    # Ajustes de max_df y min_df para soportar corpora pequeños
    vectorizer = TfidfVectorizer(stop_words="english", max_df=1.0, min_df=1)
    tfidf_matrix = vectorizer.fit_transform(contents)

    # Limitar el número de componentes para evitar errores cuando hay pocas características
    n_features = tfidf_matrix.shape[1]
    # Al menos 1 componente y como máximo n_features - 1 para que SVD sea estable
    k = max(1, min(n_components, n_features - 1))
    logger.info("Performing truncated SVD with %d components", k)
    svd = TruncatedSVD(n_components=k, random_state=42)
    lsi_matrix = svd.fit_transform(tfidf_matrix)

    return Index(tfidf_matrix=tfidf_matrix, lsi_matrix=lsi_matrix,
                 vectorizer=vectorizer, svd=svd, doc_ids=doc_ids)


def index_query(query: str, index: Index) -> Tuple[np.ndarray, np.ndarray]:
    """Transformar una consulta al espacio TF–IDF y LSI usando un índice existente.

    Parámetros
    ----------
    query : str
        Cadena de la consulta sin procesar.
    index : Index
        Índice precomputado que contiene el vectorizador y la descomposición SVD.

    Devuelve
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        La consulta en el espacio TF–IDF y en el espacio LSI reducido.
    """
    tfidf_q = index.vectorizer.transform([query])
    lsi_q = index.svd.transform(tfidf_q)
    return tfidf_q, lsi_q


if __name__ == "__main__":
    # Simple example using dummy documents
    from data_acquisition import crawl
    logging.basicConfig(level=logging.INFO)
    docs = [
        {"id": "doc1", "content": "The quick brown fox jumps over the lazy dog."},
        {"id": "doc2", "content": "Dogs are great companions and loyal animals."},
        {"id": "doc3", "content": "Foxes are wild animals that roam in forests."},
    ]
    idx = build_index(docs, n_components=2)
    q = "What animals are loyal?"
    tfidf_q, lsi_q = index_query(q, idx)
    print("Query LSI vector:", lsi_q)