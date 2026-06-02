"""
Expansión de consultas mediante retroalimentación pseudo‑relevante.

Esta función aplica el algoritmo de Rocchio combinando el vector de la
consulta con la media de los documentos recuperados para añadir
terminología relacionada.  Se asume que los resultados iniciales son
relevantes para el usuario.
"""

from __future__ import annotations

from typing import List
import numpy as np

from .indexing import Index, index_query


def rocchio_query_expansion(query: str, index: Index, top_doc_ids: List[str],
                            alpha: float = 1.0, beta: float = 0.75, num_terms: int = 3) -> str:
    """Expandir una consulta con retroalimentación pseudo‑relevante.

    Se implementa el algoritmo de Rocchio: a partir del vector de la
    consulta y de los vectores de los documentos más similares se genera
    una nueva consulta que incluye términos relacionados.

    Parámetros
    ----------
    query : str
        Cadena original de la consulta.
    index : Index
        Índice que contiene la matriz TF–IDF y el vectorizador.
    top_doc_ids : list[str]
        Identificadores de documentos considerados pseudo‑relevantes.
        Normalmente son los primeros resultados devueltos por el modelo de
        recuperación.
    alpha : float
        Peso para el vector original de la consulta.
    beta : float
        Peso para la media de los vectores pseudo‑relevantes.
    num_terms : int
        Número de nuevos términos a añadir a la consulta.

    Devuelve
    -------
    str
        La cadena de la consulta expandida.
    """
    # Compute TF–IDF vector for the query
    q_tfidf, _ = index_query(query, index)
    # Build a matrix of pseudo‑relevant document vectors
    doc_indices = []
    for doc_id in top_doc_ids:
        try:
            idx = index.doc_ids.index(doc_id)
            doc_indices.append(idx)
        except ValueError:
            continue
    if not doc_indices:
        return query
    doc_tfidfs = index.tfidf_matrix[doc_indices]
    mean_vec = doc_tfidfs.mean(axis=0)
    # Compute adjusted query vector
    expanded_vec = alpha * q_tfidf + beta * mean_vec
    # Convert to dense array for inspection
    dense_vec = np.squeeze(np.asarray(expanded_vec))
    # Get mapping from term indices to actual terms
    terms = index.vectorizer.get_feature_names_out()
    # Zero out terms already present in original query to avoid repetition
    original_terms = set(query.lower().split())
    # Select top weighted terms not already in query
    top_indices = dense_vec.argsort()[::-1]
    new_terms = []
    for idx in top_indices:
        term = terms[idx]
        if term not in original_terms:
            new_terms.append(term)
        if len(new_terms) >= num_terms:
            break
    # Append new terms to the original query
    expanded_query = query + " " + " ".join(new_terms)
    return expanded_query


if __name__ == "__main__":
    from .indexing import build_index
    # Dummy corpus
    docs = [
        {"id": "d1", "content": "dogs bark at night"},
        {"id": "d2", "content": "cats meow during the day"},
        {"id": "d3", "content": "birds sing beautifully"},
    ]
    idx = build_index(docs, n_components=2)
    query = "dogs"
    top_docs = ["d1", "d2"]
    print(rocchio_query_expansion(query, idx, top_docs, num_terms=2))