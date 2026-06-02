"""Interfaz web del sistema."""

from __future__ import annotations

import argparse
import json
import logging
import posixpath
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass
from http import HTTPStatus
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict

from . import indexing, rag, retrieval
from .web_search import expand_query_terms, search_web


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def terms(text: str) -> set[str]:
    stop = {"de", "la", "el", "los", "las", "un", "una", "y", "o", "en", "sobre", "por", "para", "con", "que", "del"}
    return {t for t in re.findall(r"\w+", norm(text)) if len(t) > 2 and t not in stop}


def local_coverage(query: str, results: list[tuple[str, float]], corpus: dict[str, dict]) -> float:
    q_terms = terms(query)
    if not q_terms:
        return 0.0
    top_text = " ".join(
        f"{corpus.get(doc_id, {}).get('title', '')} {corpus.get(doc_id, {}).get('content', '')}"
        for doc_id, _ in results[:3]
    )
    return len(q_terms & terms(top_text)) / len(q_terms)


@dataclass
class AppState:
    corpus_path: Path
    corpus: Dict[str, Dict[str, Any]]
    index: indexing.Index

    @classmethod
    def load(cls, corpus_path: Path) -> "AppState":
        with open(corpus_path, "r", encoding="utf-8") as f:
            docs = json.load(f)
        if not isinstance(docs, list):
            raise ValueError("El corpus debe ser una lista de documentos JSON.")
        corpus = {doc.get("id", f"doc_{i}"): doc for i, doc in enumerate(docs)}
        return cls(corpus_path=corpus_path, corpus=corpus, index=indexing.build_index(list(corpus.values()), 100))

    def rebuild(self) -> None:
        self.index = indexing.build_index(list(self.corpus.values()), 100)

    def save(self) -> None:
        with open(self.corpus_path, "w", encoding="utf-8") as f:
            json.dump(list(self.corpus.values()), f, ensure_ascii=False, indent=2)


class SearchHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, state: AppState, **kwargs):
        self.state = state
        super().__init__(*args, **kwargs)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/search":
            return super().do_GET()

        params = urllib.parse.parse_qs(parsed.query)
        query = params.get("q", [""])[0].strip()
        top = int(params.get("top", ["5"])[0])
        if not query:
            return self.json_response({"error": "Consulta vacía"}, HTTPStatus.BAD_REQUEST)

        state = self.state
        local_results = retrieval.hybrid_search(state.index, state.corpus, query, k=top)
        max_score = max((s for _, s in local_results), default=0.0)
        coverage = local_coverage(query, local_results, state.corpus)
        q_tfidf, _ = indexing.index_query(query, state.index)
        out_of_vocab = q_tfidf.nnz == 0

        web_activated = False
        web_docs_recovered = 0
        web_docs_added = 0
        web_ids: set[str] = set()
        web_query = query
        reason = f"local: score={max_score:.3f}, cobertura={coverage:.2f}, fuera_vocab={out_of_vocab}"

        if out_of_vocab or coverage < 0.25 or max_score < 0.25:
            web_activated = True
            web_query = f"{query} {expand_query_terms(query)}".strip()
            print(f"INFO: búsqueda web activada -> {web_query}")
            web_docs = search_web(web_query, k=max(top * 2, 8))
            web_docs_recovered = len(web_docs)

            for doc in web_docs:
                doc_id = doc.get("id") or doc.get("title")
                if not doc_id:
                    continue
                doc["id"] = doc_id
                web_ids.add(doc_id)
                if doc_id not in state.corpus:
                    state.corpus[doc_id] = doc
                    web_docs_added += 1

            if web_docs_added:
                state.rebuild()
                state.save()

            final_results = retrieval.hybrid_search(state.index, state.corpus, web_query, k=top, web_ids=web_ids)
            reason = (
                f"web activada: score_local={max_score:.3f}, cobertura={coverage:.2f}, "
                f"fuera_vocab={out_of_vocab}, recuperados={web_docs_recovered}, añadidos={web_docs_added}"
            )
        else:
            final_results = local_results

        answer = rag.generate_answer(web_query, final_results, state.corpus)
        payload = {
            "query": query,
            "expanded_query": web_query,
            "web_activated": web_activated,
            "web_docs_recovered": web_docs_recovered,
            "web_docs_added": web_docs_added,
            "max_score_local": max_score,
            "local_coverage": coverage,
            "reason": reason,
            "results": [
                {
                    "id": doc_id,
                    "title": state.corpus.get(doc_id, {}).get("title", doc_id),
                    "score": score,
                    "source": state.corpus.get(doc_id, {}).get("source", "local"),
                    "origin": state.corpus.get(doc_id, {}).get("origin", "local"),
                }
                for doc_id, score in final_results
            ],
            "answer": answer,
        }
        return self.json_response(payload)

    def json_response(self, payload: dict, status: HTTPStatus = HTTPStatus.OK):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def translate_path(self, path):
        web_root = Path(__file__).parent / "web"
        path = posixpath.normpath(urllib.parse.unquote(path))
        if path.startswith("/"):
            path = path[1:]
        filepath = web_root / path
        if filepath.is_dir():
            filepath = filepath / "index.html"
        return str(filepath)


def run_server(corpus_path: Path, port: int = 8000) -> None:
    logging.basicConfig(level=logging.INFO)
    state = AppState.load(corpus_path)
    handler = lambda *args, **kwargs: SearchHandler(*args, state=state, **kwargs)
    server = HTTPServer(("", port), handler)
    logging.info("Servidor en http://localhost:%d", port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="Interfaz web del sistema de recuperación")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    run_server(args.corpus, args.port)


if __name__ == "__main__":
    main()
