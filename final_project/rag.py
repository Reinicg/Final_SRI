"""
Generación aumentada con recuperación (RAG) simplificada.

``generate_answer`` toma los documentos recuperados y extrae las primeras
frases de cada uno para crear una respuesta compacta.  Esta
implementación evita utilizar modelos de lenguaje y sirve como
aproximación básica.
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Any


def split_sentences(text: str) -> List[str]:
    """Dividir el texto en frases de forma muy simple.

    Esta función separa las oraciones por puntos.  Para un sistema
    robusto se debería emplear una biblioteca como NLTK o SpaCy para
    segmentación de frases.
    """
    return [sent.strip() for sent in text.replace("\n", " ").split(".") if sent.strip()]


def generate_answer(query: str, results: List[Tuple[str, float]], corpus: Dict[str, Dict[str, Any]], max_sentences: int = 3) -> str:
    """Generar una respuesta a la consulta a partir de los documentos recuperados.

    Parámetros
    ----------
    query : str
        Pregunta del usuario o consulta de búsqueda.
    results : list[tuple[str, float]]
        Lista de identificadores de documentos con sus puntuaciones de
        similitud, normalmente devuelta por :meth:`retrieval.RetrievalModel.search`.
    corpus : dict
        Mapeo desde identificador de documento al diccionario completo
        con la información del documento.
    max_sentences : int
        Número máximo de frases que se extraerán de cada documento
        para formar la respuesta.  La respuesta contendrá como máximo
        ``len(results) * max_sentences`` frases.

    Devuelve
    -------
    str
        Respuesta sintetizada compuesta por fragmentos breves de los
        documentos principales.  En un sistema RAG real este texto
        podría ser generado por un modelo de lenguaje.
    """
    excerpts: List[str] = []
    for doc_id, _score in results:
        doc = corpus.get(doc_id)
        if not doc:
            continue
        sentences = split_sentences(doc.get("content", ""))
        excerpts.extend(sentences[:max_sentences])
    if not excerpts:
        return "Lo siento, no se encontraron documentos relevantes para responder a la consulta."
    # Concatenate excerpts separated by blank lines for readability
    answer = "\n\n".join(excerpts)
    return answer


if __name__ == "__main__":
    # Demonstration using dummy docs
    corpus = {
        "doc1": {"content": "Python is a programming language. It is widely used in data science. It has simple syntax."},
        "doc2": {"content": "Java is a compiled language. It powers many enterprise systems."},
    }
    results = [("doc1", 0.9), ("doc2", 0.8)]
    q = "Tell me about programming languages"
    print(generate_answer(q, results, corpus))