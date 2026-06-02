"""
Métricas de evaluación para sistemas de recuperación.

Incluye funciones para calcular precisión, recall, F1, MRR y NDCG a
distintas profundidades.  ``evaluate_system`` agrupa los resultados de
múltiples consultas y devuelve promedios.
"""

from __future__ import annotations

from typing import List, Dict, Set, Tuple
import math


def precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Calcular la Precisión@k para una sola consulta."""
    if k == 0:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc_id in retrieved_k if doc_id in relevant)
    return hits / k


def recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Calcular el Recall@k para una sola consulta."""
    if not relevant:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc_id in retrieved_k if doc_id in relevant)
    return hits / len(relevant)


def f1_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Calcular F1@k para una sola consulta."""
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def reciprocal_rank(retrieved: List[str], relevant: Set[str]) -> float:
    """Calcular el recíproco de la posición del primer documento relevante."""
    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def dcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Calcular el DCG (ganancia acumulada descontada) hasta la posición k."""
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(i + 1)
    return dcg


def ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """Calcular el NDCG (ganancia acumulada descontada normalizada) hasta k."""
    ideal_retrieved = list(relevant)  # ideal ranking contains all relevant docs
    ideal_dcg = dcg_at_k(ideal_retrieved, relevant, min(k, len(relevant)))
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / ideal_dcg


def evaluate_query(retrieved: List[str], relevant: Set[str], k: int) -> Dict[str, float]:
    """Evaluar una sola consulta usando varias métricas."""
    return {
        "precision@k": precision_at_k(retrieved, relevant, k),
        "recall@k": recall_at_k(retrieved, relevant, k),
        "f1@k": f1_at_k(retrieved, relevant, k),
        "mrr": reciprocal_rank(retrieved, relevant),
        "ndcg@k": ndcg_at_k(retrieved, relevant, k),
    }


def evaluate_system(results: Dict[str, List[str]], ground_truth: Dict[str, Set[str]], k: int) -> Dict[str, float]:
    """Evaluar un sistema de recuperación completo sobre varias consultas.

    Parámetros
    ----------
    results : dict
        Mapeo desde el identificador de consulta a la lista de documentos
        recuperados ordenados por relevancia (tal como los produce el
        sistema).
    ground_truth : dict
        Mapeo desde el identificador de consulta al conjunto de
        documentos relevantes.
    k : int
        Posición de corte para las métricas calculadas a la profundidad k.

    Devuelve
    -------
    dict
        Diccionario con las métricas promediadas en todas las consultas.
    """
    metrics_sum = {"precision@k": 0.0, "recall@k": 0.0, "f1@k": 0.0, "mrr": 0.0, "ndcg@k": 0.0}
    n = 0
    for query_id, relevant in ground_truth.items():
        retrieved = results.get(query_id, [])
        if not retrieved:
            continue
        m = evaluate_query(retrieved, relevant, k)
        for key, value in m.items():
            metrics_sum[key] += value
        n += 1
    if n == 0:
        return metrics_sum
    return {key: value / n for key, value in metrics_sum.items()}


if __name__ == "__main__":
    # Example evaluation
    ground_truth = {
        "q1": {"d1", "d3"},
        "q2": {"d2"},
    }
    retrieved_results = {
        "q1": ["d3", "d2", "d1"],
        "q2": ["d1", "d2"],
    }
    print(evaluate_system(retrieved_results, ground_truth, k=2))