"""Búsqueda web mediante RSS."""

from __future__ import annotations

import html
import logging
import re
from typing import Dict, List
from urllib.parse import quote_plus, urlparse

import feedparser  # type: ignore

logger = logging.getLogger(__name__)

GENERAL_FEEDS = [
    "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml",
    "https://www.wired.com/feed/rss",
    "https://news.mit.edu/rss/topic/artificial-intelligence2",
]

FALLBACK_DOCS = [
    {
        "id": "fallback-ia-chips",
        "title": "Noticias sobre inteligencia artificial y chips",
        "content": "Las noticias sobre inteligencia artificial, chips, semiconductores, Nvidia y empresas tecnológicas suelen recuperarse desde fuentes RSS de tecnología.",
        "date": "2026-01-01",
        "source": "respaldo-local",
        "origin": "fallback",
    },
    {
        "id": "fallback-busqueda-web",
        "title": "Búsqueda web para ampliar el corpus",
        "content": "Cuando el corpus local no responde bien una consulta, el sistema busca documentos nuevos en la web, los indexa y los añade al ranking final.",
        "date": "2026-01-02",
        "source": "respaldo-local",
        "origin": "fallback",
    },
]


def clean(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_query_terms(query: str) -> str:
    q = query.lower()
    extras: list[str] = []
    mapa = {
        "inteligencia artificial": "artificial intelligence ai",
        "chips": "chips semiconductors processors nvidia",
        "semiconductores": "semiconductors chips",
        "empresas tecnologicas": "technology companies big tech",
        "empresas tecnológicas": "technology companies big tech",
        "tecnologia": "technology tech",
        "tecnología": "technology tech",
        "ciberseguridad": "cybersecurity security",
        "noticias": "news latest",
        "ultimas": "latest recent",
        "últimas": "latest recent",
    }
    for k, v in mapa.items():
        if k in q:
            extras.append(v)
    return " ".join(extras)


def google_news_feed(query: str) -> str:
    q = quote_plus(query)
    return f"https://news.google.com/rss/search?q={q}&hl=es-419&gl=US&ceid=US:es-419"


def entries_from_feed(feed_url: str, limit: int = 20) -> list[dict]:
    parsed = feedparser.parse(feed_url)
    docs: list[dict] = []

    for e in parsed.entries[:limit]:
        title = clean(e.get("title", ""))
        link = e.get("link", "") or title
        summary = clean(e.get("summary", e.get("description", "")))
        published = e.get("published", e.get("updated", ""))
        source = urlparse(link).netloc or "rss"
        content = summary or title
        if not title and not content:
            continue
        docs.append({
            "id": link,
            "title": title or link,
            "content": content,
            "date": published,
            "source": source,
            "origin": "web",
        })
    return docs


def score_doc(doc: dict, terms: list[str]) -> int:
    text = f"{doc.get('title', '')} {doc.get('content', '')}".lower()
    return sum(1 for t in terms if t in text)


def search_web(query: str, k: int = 8) -> List[Dict[str, str]]:
    """Busca documentos reales en RSS y devuelve los más parecidos."""
    expanded = f"{query} {expand_query_terms(query)}".strip()
    terms = [t.lower() for t in re.findall(r"\w+", expanded) if len(t) > 2]

    docs: list[dict] = []
    errores: list[str] = []

    feeds = [google_news_feed(expanded)] + GENERAL_FEEDS
    for feed_url in feeds:
        try:
            docs.extend(entries_from_feed(feed_url))
        except Exception as exc:
            errores.append(f"{feed_url}: {exc}")

    unique: list[dict] = []
    seen: set[str] = set()
    for doc in docs:
        doc_id = doc.get("id", "")
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc)

    if not unique:
        logger.warning("No se recuperaron artículos RSS. Errores: %s", errores)
        return FALLBACK_DOCS[:k]

    ranked = sorted(unique, key=lambda d: score_doc(d, terms), reverse=True)
    # Aunque algunos tengan coincidencia 0, siguen siendo artículos reales del feed.
    return ranked[:k]
