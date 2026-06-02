"""
Base de datos vectorial en memoria para almacenar embeddings.

La clase ``VectorDatabase`` envuelve ``NearestNeighbors`` de scikit‑learn
para realizar búsquedas por similitud.  Se utiliza con corpus pequeños o
medianos; para conjuntos grandes se recomienda FAISS u otras
implementaciones.
"""

from __future__ import annotations

from typing import List, Iterable, Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


class VectorDatabase:
    """Base de datos vectorial en memoria usando NearestNeighbors."""

    def __init__(self, n_neighbors: int = 10, metric: str = "cosine") -> None:
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self.n_neighbors = n_neighbors
        self.metric = metric
        self._nn: NearestNeighbors | None = None

    def add_documents(self, ids: Iterable[str], vectors: Iterable[np.ndarray]) -> None:
        """Añadir nuevos documentos a la base de datos vectorial.

        Parámetros
        ----------
        ids : iterable[str]
            Identificadores de documento.
        vectors : iterable[array-like]
            Embeddings correspondientes a cada identificador.  Todos
            los vectores deben tener la misma dimensionalidad.
        """
        for doc_id, vec in zip(ids, vectors):
            self._ids.append(doc_id)
            self._embeddings.append(np.asarray(vec).flatten())
        # Invalidate the search index when adding new documents
        self._nn = None

    def _build_index(self) -> None:
        """Construir el índice NearestNeighbors si es necesario."""
        if self._nn is None and self._embeddings:
            X = np.vstack(self._embeddings)
            self._nn = NearestNeighbors(n_neighbors=self.n_neighbors,
                                        metric=self.metric)
            self._nn.fit(X)

    def query(self, vector: np.ndarray, k: int | None = None) -> List[Tuple[str, float]]:
        """Devolver los ``k`` vecinos más cercanos para un vector de consulta.

        Parámetros
        ----------
        vector : array-like
            Embedding de consulta.
        k : int | None
            Número de vecinos a devolver.  Por defecto se utiliza el
            número definido al construir la base de datos.

        Devuelve
        -------
        list[tuple[str, float]]
            Lista de pares (identificador, distancia).  Para el caso de
            la métrica coseno, distancias menores implican mayor similitud.
        """
        self._build_index()
        if self._nn is None:
            return []
        k = k or self.n_neighbors
        distances, indices = self._nn.kneighbors(np.asarray(vector).reshape(1, -1), n_neighbors=k)
        results: List[Tuple[str, float]] = []
        for dist, idx in zip(distances.flatten(), indices.flatten()):
            results.append((self._ids[idx], float(dist)))
        return results


if __name__ == "__main__":
    # Example: store some 2D vectors and query
    db = VectorDatabase(n_neighbors=2)
    doc_ids = ["a", "b", "c"]
    vecs = [np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([0.5, 0.5])]
    db.add_documents(doc_ids, vecs)
    q = np.array([0.6, 0.4])
    print("Nearest neighbours:", db.query(q))