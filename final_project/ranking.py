"""
ranking.py
----------

Funciones para ordenar los documentos recuperados.  Por defecto se
utilizan las puntuaciones de similitud producidas por el modelo de
recuperación, pero se pueden ajustar con señales adicionales como la
recencia de la publicación o la popularidad del contenido.  Estos
parámetros extra se pasan a través de ``metadata``, un diccionario
indexado por identificador de documento.
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Any
from datetime import datetime


def rank_results(
    results: List[Tuple[str, float]],
    metadata: Dict[str, Dict[str, Any]] | None = None,
) -> List[Tuple[str, float]]:
    """Ordena una lista de resultados aplicando heurísticas adicionales.

    Cada elemento de ``results`` es una tupla ``(id, similitud)``.  Si
    ``metadata`` contiene información como la fecha de publicación o una
    puntuación de popularidad, se calcula un ajuste sobre la similitud
    para priorizar documentos más recientes o más populares.  La fecha
    debe estar en formato ISO (YYYY-MM-DD) para poder convertirla a
    ``datetime``.

    Parameters
    ----------
    results : list of (str, float)
        Lista de identificadores de documento con su puntuación de similitud.
    metadata : dict[str, dict], optional
        Diccionario con metadatos adicionales por identificador.  Puede
        incluir las claves ``date`` (cadena ISO) y ``popularity`` (número
        entre 0 y 1).

    Returns
    -------
    list of (str, float)
        Lista ordenada de documentos con sus puntuaciones ajustadas.
    """
    if not results:
        return []
    # Si no hay metadatos, ordenar solo por similitud
    if not metadata:
        return sorted(results, key=lambda x: x[1], reverse=True)
    # Precalcular valores máximos para normalizar
    dates = []
    popularities = []
    for doc_id in (doc_id for doc_id, _ in results):
        meta = metadata.get(doc_id)
        if not meta:
            continue
        if meta.get("date"):
            try:
                dates.append(datetime.fromisoformat(meta["date"]))
            except Exception:
                pass
        if meta.get("popularity") is not None:
            popularities.append(float(meta["popularity"]))
    # Valores para normalizar
    max_date = max(dates) if dates else None
    min_date = min(dates) if dates else None
    max_pop = max(popularities) if popularities else None
    min_pop = min(popularities) if popularities else None
    adjusted: List[Tuple[str, float]] = []
    for doc_id, sim in results:
        bonus = 0.0
        meta = metadata.get(doc_id, {})
        # Ajuste por recencia: documentos más recientes reciben un pequeño extra
        date_str = meta.get("date")
        if date_str and max_date and min_date:
            try:
                d = datetime.fromisoformat(date_str)
                # normalizar entre 0 y 1
                if max_date > min_date:
                    rec = (d - min_date).total_seconds() / (max_date - min_date).total_seconds()
                else:
                    rec = 1.0
                bonus += 0.1 * rec
            except Exception:
                pass
        # Ajuste por popularidad
        pop = meta.get("popularity")
        if pop is not None and max_pop is not None and min_pop is not None:
            pop_val = float(pop)
            if max_pop > min_pop:
                norm_pop = (pop_val - min_pop) / (max_pop - min_pop)
            else:
                norm_pop = 1.0
            bonus += 0.05 * norm_pop
        adjusted.append((doc_id, sim + bonus))
    # Ordenar por puntuación ajustada
    return sorted(adjusted, key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    # Demonstrate ranking with dummy metadata
    raw_results = [("doc1", 0.8), ("doc2", 0.75), ("doc3", 0.9)]
    meta = {"doc2": {"recency_score": 5.0}, "doc3": {"recency_score": 1.0}}
    print("Ranked:", rank_results(raw_results, meta))