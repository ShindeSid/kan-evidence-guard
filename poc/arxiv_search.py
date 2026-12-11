"""Retrieve a supporting passage for a question from arXiv abstracts.

Useful for research-style questions that Wikipedia covers poorly. The search uses the question only
(never the answer). Abstracts of the top papers are treated as pages and passed through the same
sentence selection as Wikipedia.
"""
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from wiki import MAX_TRIES, TIMEOUT, USER_AGENT, WikiError, _STOP, select_passage

API = "http://export.arxiv.org/api/query"
N_PAPERS = 5
_NS = {"a": "http://www.w3.org/2005/Atom"}


def build_query(question: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in _STOP and len(w) > 2]
    return " OR ".join(f"all:{w}" for w in dict.fromkeys(words))


def parse_feed(xml_text: str) -> list:
    """Returns [{"title", "summary", "url"}] from an arXiv Atom feed."""
    root = ET.fromstring(xml_text)
    papers = []
    for e in root.findall("a:entry", _NS):
        title = " ".join((e.findtext("a:title", "", _NS) or "").split())
        summary = " ".join((e.findtext("a:summary", "", _NS) or "").split())
        url = (e.findtext("a:id", "", _NS) or "").strip()
        if title and summary:
            papers.append({"title": title, "summary": summary, "url": url})
    return papers


def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(MAX_TRIES):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < MAX_TRIES - 1:
                time.sleep(3 * (attempt + 1))   # arXiv asks clients to wait several seconds between calls
                continue
            raise WikiError(f"arXiv returned HTTP {e.code}.") from e
        except Exception as e:
            raise WikiError(f"Could not reach arXiv ({type(e).__name__}).") from e


def retrieve(question: str, semantic: bool = False) -> dict:
    query = build_query(question)
    if not query:
        raise WikiError("The question has no searchable words.")
    params = {"search_query": query, "start": 0, "max_results": N_PAPERS, "sortBy": "relevance"}
    papers = parse_feed(_fetch(f"{API}?{urllib.parse.urlencode(params)}"))
    if not papers:
        raise WikiError("arXiv has no paper matching this question. Paste a passage yourself instead.")
    pages = {p["title"]: p["summary"] for p in papers}
    passage = select_passage(question, pages, semantic=semantic)
    if not passage:
        raise WikiError("Found arXiv papers but no sentence relevant to the question. Paste a passage yourself.")
    used = [p for p in papers if any(s in passage for s in re.split(r"(?<=[.!?])\s+", p["summary"]))]
    return {"passage": passage, "sources": [{"title": p["title"], "url": p["url"]} for p in (used or papers[:1])]}
