"""
Interfaz de línea de comandos.

Este módulo ofrece una interfaz mínima por consola para interactuar con
el sistema de recuperación de información.  Permite al usuario
descargar páginas web a partir de URLs semilla, construir el índice
LSI, ejecutar consultas, obtener los resultados ordenados y generar
respuestas sintetizadas mediante el módulo RAG.  En una aplicación
completa esta interfaz sería sustituida por una interfaz gráfica o
web.  Además, la interfaz detecta cuándo el corpus local no ofrece
suficiente información y llama al módulo de búsqueda web para
incorporar artículos de fuentes RSS.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import unicodedata
from pathlib import Path

from . import data_acquisition, indexing, retrieval, ranking, rag
from .web_search import search_web, expand_query_terms




def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _tokens(text: str) -> list[str]:
    stop = {"de", "la", "el", "los", "las", "un", "una", "y", "o", "en", "sobre", "por", "para", "con", "que", "del"}
    return [t for t in re.findall(r"\w+", _norm(text)) if len(t) > 2 and t not in stop]


def _local_coverage(query: str, results: list[tuple[str, float]], corpus: dict[str, dict]) -> float:
    q_terms = set(_tokens(query))
    if not q_terms:
        return 0.0
    top_text = " ".join(
        f"{corpus.get(doc_id, {}).get('title', '')} {corpus.get(doc_id, {}).get('content', '')}"
        for doc_id, _ in results[:3]
    )
    local_terms = set(_tokens(top_text))
    return len(q_terms & local_terms) / len(q_terms)

def load_corpus(json_path: Path) -> list[dict]:
    """Load a corpus from a JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_corpus(corpus: list[dict], json_path: Path) -> None:
    """Save a corpus to a JSON file."""
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini search engine demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Crawl subcommand
    crawl_parser = subparsers.add_parser("crawl", help="Crawl seed URLs and save corpus")
    crawl_parser.add_argument("--urls", nargs="+", required=True, help="Seed URLs to fetch")
    crawl_parser.add_argument("--max-pages", type=int, default=10, help="Maximum number of pages to crawl")
    crawl_parser.add_argument("--output", type=Path, required=True, help="Path to save the corpus JSON")

    # Search subcommand
    search_parser = subparsers.add_parser("search", help="Search the corpus")
    search_parser.add_argument("--corpus", type=Path, required=True, help="Path to corpus JSON file")
    search_parser.add_argument("--components", type=int, default=100, help="Number of LSI components")
    search_parser.add_argument("--query", required=True, help="Query string")
    search_parser.add_argument("--top", type=int, default=5, help="Number of top results to display")
    search_parser.add_argument("--rag", action="store_true", help="Generate answer using RAG")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.command == "crawl":
        documents = data_acquisition.crawl(args.urls, max_pages=args.max_pages)
        save_corpus(documents, args.output)
        print(f"Saved {len(documents)} documents to {args.output}")
        return

    if args.command == "search":
        corpus_list = load_corpus(args.corpus)
        corpus = {doc["id"]: doc for doc in corpus_list}
        idx = indexing.build_index(corpus_list, n_components=args.components)
        model = retrieval.RetrievalModel(idx)
        raw_results = retrieval.hybrid_search(idx, corpus, args.query, k=args.top)
        max_score = max((score for _, score in raw_results), default=0.0)
        coverage = _local_coverage(args.query, raw_results, corpus)
        q_tfidf, _ = indexing.index_query(args.query, idx)
        out_of_vocab = q_tfidf.nnz == 0

        final_query = args.query
        if out_of_vocab or coverage < 0.25 or max_score < 0.20:
            print(f"INFO: búsqueda web activada (score={max_score:.3f}, cobertura={coverage:.2f}, fuera_vocab={out_of_vocab})")
            web_query = f"{args.query} {expand_query_terms(args.query)}".strip()
            for doc in search_web(web_query, k=max(args.top, 5)):
                corpus[doc["id"]] = doc
            idx = indexing.build_index(list(corpus.values()), n_components=args.components)
            model = retrieval.RetrievalModel(idx)
            final_query = web_query
            raw_results = retrieval.hybrid_search(idx, corpus, final_query, k=args.top)
        else:
            print(f"INFO: búsqueda local suficiente (score={max_score:.3f}, cobertura={coverage:.2f})")

        ranked = ranking.rank_results(raw_results, metadata=None)
        print("\nTop results:")
        for pos, (doc_id, score) in enumerate(ranked, 1):
            title = corpus.get(doc_id, {}).get("title", doc_id)
            print(f"{pos}. {title} (score={score:.3f})")
        if args.rag:
            answer = rag.generate_answer(final_query, ranked, corpus)
            print("\nAnswer:\n")
            print(answer)
        return

    parser.print_help()


if __name__ == "__main__":
    main()