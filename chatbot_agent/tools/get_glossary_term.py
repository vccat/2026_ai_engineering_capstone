from __future__ import annotations

from functools import lru_cache
from typing import Optional

import requests
import re


REQUEST_TIMEOUT = 10
SIMPLE_WIKI_API_URL = "https://simple.wikipedia.org/w/api.php"

# -----------------------------
# Helpers
# -----------------------------
def clean_text(text: str) -> str:
    return " ".join(text.split())

def remove_wiki_sections(text: str) -> str:
    """
    Remove everything starting from the first wiki-style section header, e.g. '=='
    """
    parts = re.split(r"\s==+\s", text, maxsplit=1)
    return parts[0].strip()



@lru_cache(maxsize=512)
def fetch_simple_wikipedia_extract(term: str) -> Optional[dict]:
    normalized_term = term.strip()
    if not normalized_term:
        return None

    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": normalized_term,
        "formatversion": 2,
    }

    headers = {
        "User-Agent": "chatbot-agent-glossary/0.1"
    }

    try:
        response = requests.get(
            SIMPLE_WIKI_API_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()

        pages = data.get("query", {}).get("pages", [])
        if not pages:
            return None

        page = pages[0]
        if page.get("missing"):
            return None

        title = page.get("title")
        extract = page.get("extract")

        if not extract:
            return None

        return {
            "title": title,
            "extract": extract,
            "page_url": f"https://simple.wikipedia.org/wiki/{title.replace(' ', '_')}",
        }

    except requests.RequestException:
        return None
    except ValueError:
        return None


def format_glossary_result(term: str, data: dict) -> str:
    title = clean_text(str(data.get("title", term)))
    extract = clean_text(str(data.get("extract", "")))
    page_url = data.get("page_url")

    if not extract:
        return f"No glossary definition found for '{term}'."

    extract = remove_wiki_sections(extract)

    lines = [
        f"Glossary term: {title}",
        f"Definition: {extract}",
    ]

    if page_url:
        lines.append(f"Source: {page_url}")

    return "\n".join(lines)


def glossary_lookup(term: str) -> str:
    normalized_term = term.strip()
    if not normalized_term:
        return "No glossary term was provided."

    data = fetch_simple_wikipedia_extract(normalized_term)
    if data is None:
        return f"No glossary definition found for '{normalized_term}'."

    return format_glossary_result(normalized_term, data)