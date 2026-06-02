"""
Rutinas sencillas para obtener documentos desde la web.

Incluye ``fetch_page``, que recupera una página y devuelve un diccionario con
su identificador, título y contenido principal, y ``crawl``, que itera
sobre una lista de URLs semillas.  Este módulo sirve de base para un
crawler más completo que respete políticas de acceso y límites de
profundidad.
"""

from __future__ import annotations

import logging
import time
from typing import Iterable, List, Dict

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

def fetch_page(url: str, timeout: int = 10) -> Dict[str, str] | None:
    """Descargar una página web y extraer su título y contenido textual.

    Parámetros
    ----------
    url : str
        URL que se desea descargar.
    timeout : int
        Tiempo máximo de espera en segundos para la solicitud HTTP.

    Devuelve
    -------
    dict o None
        Un diccionario con las claves ``id``, ``title`` y ``content``.
        Devuelve ``None`` si la solicitud falla o si no se extrae
        contenido útil.
    """
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None

    soup = BeautifulSoup(response.text, "html.parser")
    # Extract the title if present
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else url

    # Very naive extraction of visible text by concatenating text from <p> tags
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    content = "\n".join(paragraphs)

    if not content:
        return None

    return {"id": url, "title": title, "content": content}


def crawl(urls: Iterable[str], max_pages: int = 10, delay: float = 1.0) -> List[Dict[str, str]]:
    """Recorrer una secuencia de URLs y devolver una lista de documentos.

    Parámetros
    ----------
    urls : iterable[str]
        URLs semilla que se desean descargar.  En esta versión sólo
        se procesan las páginas indicadas; no se siguen enlaces de
        manera automática.  Para implementar un crawler completo sería
        necesario ampliar esta función para encolar enlaces descubiertos
        respetando robots.txt y límites de profundidad.
    max_pages : int
        Número máximo de páginas a descargar.  La función se detiene
        cuando alcanza este límite.
    delay : float
        Tiempo de espera en segundos entre descargas para respetar las
        prácticas de crawling cortés.

    Devuelve
    -------
    list[dict]
        Lista de diccionarios de documentos tal y como los devuelve
        :func:`fetch_page`.
    """
    documents: List[Dict[str, str]] = []
    for url in urls:
        if len(documents) >= max_pages:
            break
        doc = fetch_page(url)
        if doc:
            documents.append(doc)
            logger.info("Fetched %s", url)
        time.sleep(delay)
    return documents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Example usage: crawl a couple of news sites
    seed_urls = [
        "https://www.bbc.com/news/world-us-canada-62092520",
        "https://www.nytimes.com/2026/05/29/technology/ai-advances.html",
    ]
    docs = crawl(seed_urls, max_pages=2)
    for doc in docs:
        print(f"Document ID: {doc['id']}\nTitle: {doc['title']}\nContent snippet: {doc['content'][:200]}\n")