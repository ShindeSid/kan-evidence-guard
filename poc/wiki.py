"""Retrieve a supporting passage for a question from Wikipedia.

The grounded classifier needs a passage to check an answer against. This module finds one: it searches
Wikipedia with the question, downloads the text of the top pages, and keeps the few sentences that
best match the question. The search uses the question only, never the answer, so a wrong answer cannot
pull in text that happens to support it.
"""
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from data import split_sentences

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "KANHallucinationResearch/1.0 (university project; contact via repository owner)"
TIMEOUT = 15
MAX_TRIES = 3
MAX_CANDIDATES = 500   # sentences passed to the semantic ranker
N_PAGES = 3
N_SENTENCES = 3
MAX_PASSAGE_CHARS = 800
MIN_SENTENCE_WORDS = 6

_STOP = frozenset(
    "a an the is are was were of in on at to for and or with as that this it its by from has have had be been "
    "who whom what which how many much when where why does did do his her their".split()
)


class WikiError(Exception):
    """Retrieval failed for a reason worth showing the user (offline, no matching page, ...)."""


_CACHE = {}
CACHE_SECONDS = 600


def _get_json(params: dict) -> dict:
    """GET the API with retry on transient errors. Results are cached for a few minutes, so asking the
    same question again (or re-running a demo) costs no extra requests."""
    key = tuple(sorted(params.items()))
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    data = _fetch_json(params)
    _CACHE[key] = (time.time(), data)
    return data


def _fetch_json(params: dict) -> dict:
    url = f"{API}?{urllib.parse.urlencode({**params, 'format': 'json', 'formatversion': 2})}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(MAX_TRIES):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            # 429 / 5xx are transient: wait (honouring Retry-After) and try again.
            if e.code in (429, 500, 502, 503, 504) and attempt < MAX_TRIES - 1:
                time.sleep(min(float(e.headers.get("Retry-After") or 0) or 1.5 * (attempt + 1), 8))
                continue
            if e.code == 429:
                raise WikiError("Wikipedia is rate-limiting requests right now. Wait a few seconds and try again.") from e
            raise WikiError(f"Wikipedia returned HTTP {e.code}.") from e
        except Exception as e:
            raise WikiError(f"Could not reach Wikipedia ({type(e).__name__}).") from e


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "d"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _stems(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _STOP and len(w) > 1}


def search_pages(question: str, limit: int = N_PAGES) -> dict:
    """One request: the top search hits with their introductions, as {title: intro text} in rank order."""
    data = _get_json({"action": "query", "generator": "search", "gsrsearch": question, "gsrlimit": limit,
                      "gsrnamespace": 0, "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max",
                      "redirects": 1})
    pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
    return {p["title"]: (p.get("extract") or "") for p in pages}


def fetch_page_text(title: str) -> str:
    data = _get_json({"action": "query", "prop": "extracts", "explaintext": 1, "titles": title, "redirects": 1})
    pages = data.get("query", {}).get("pages", [])
    return (pages[0].get("extract") or "") if pages else ""


def page_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))


_END_SECTIONS = frozenset(
    ["references", "see also", "external links", "further reading", "notes", "bibliography", "sources",
     "citations", "footnotes", "notes and references"]
)
_CITATION = re.compile(r"\b(ISBN|ISSN|doi|PMID|PMC|Retrieved|Archived|pp?\.)\b|\(\d{4}\)\.|\bet al\b")


def _clean_sentences(text: str) -> list:
    """Real sentences from the article body: skips headings, stops at References / See also / External
    links (which hold citations and lists, not statements of fact), and drops citation-style lines and
    fragments that do not end like a sentence."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("="):
            if line.strip("= ").lower() in _END_SECTIONS:
                break
            continue
        for s in split_sentences(line):
            if (len(s.split()) >= MIN_SENTENCE_WORDS and s[-1] in ".!?" and s[0].isupper()
                    and not _CITATION.search(s)):
                out.append(s)
    return out


def select_passage(question: str, pages: dict, n: int = N_SENTENCES, semantic: bool = False) -> str:
    """pages maps title -> full text. Keyword ranking scores each sentence by the question terms it
    shares; a sentence from a page whose title is named in the question gets a bonus, because such pages
    often refer to their subject by pronoun ("She died in 1934 from ..."). With semantic=True the
    candidates (best MAX_CANDIDATES by keyword score) are re-ranked by embedding similarity to the
    question, which also finds sentences that answer it in different words."""
    q = _stems(question)
    rows = []   # (sentence, its stems, page named in the question)
    for title, text in pages.items():
        title_named = bool(_stems(title)) and _stems(title) <= q
        rows.extend((s, _stems(s), title_named) for s in _clean_sentences(text))
    if not rows:
        return ""
    # Rare terms count for more: the entity name appears in nearly every sentence of its own page, so
    # the distinctive word in the question ("die", "discover") is what finds the answering sentence.
    df = {}
    for _s, stems, _t in rows:
        for w in stems & q:
            df[w] = df.get(w, 0) + 1
    weight = {w: math.log(1 + len(rows) / c) for w, c in df.items()}
    scored = [(sum(weight[w] for w in stems & q) + (1.0 if named else 0.0), i, s)
              for i, (s, stems, named) in enumerate(rows)]
    if semantic:
        from semantic import similarities
        pool = sorted(scored, key=lambda t: (-t[0], t[1]))[:MAX_CANDIDATES]
        sims = similarities(question, [t[2] for t in pool])
        top_kw = max(t[0] for t in pool) or 1.0
        # Hybrid: embedding similarity plus half-weight keyword score. Pure embeddings drift to generic
        # sentences about the topic; the keyword term keeps sentences that name the question's key words.
        combined = [float(sims[i]) + 0.5 * pool[i][0] / top_kw for i in range(len(pool))]
        best = [pool[i] for i in sorted(range(len(pool)), key=lambda i: -combined[i])[:n]]
    else:
        best = sorted(scored, key=lambda t: (-t[0], t[1]))[:n]
        if best[0][0] <= 0:
            return ""
    passage = " ".join(s for _score, _o, s in sorted(best, key=lambda t: t[1]))
    return passage[:MAX_PASSAGE_CHARS].rsplit(" ", 1)[0] if len(passage) > MAX_PASSAGE_CHARS else passage


_ENTITY = re.compile(r"\b[A-Z][\w'.-]*(?:\s+(?:(?:of|the|and|de|von|van)\s+)*[A-Z][\w'.-]*)*")


def named_entities(question: str) -> list:
    """Capitalised names in the question, longest first ("Where was Albert Einstein born?" ->
    ["Albert Einstein"]). The first word of the question is skipped: it is capitalised only because it
    starts the sentence. Search ranking can bury the page about the person or place the question names
    (it returned the physicist's son first), so these are tried as exact page titles."""
    words = question.strip().split(None, 1)
    rest = words[1] if len(words) > 1 else ""
    found = [m.group(0).strip() for m in _ENTITY.finditer(rest)]
    found = [e for e in found if e.lower() not in _STOP and len(e) > 2]
    return sorted(dict.fromkeys(found), key=lambda e: -len(e))


def _best_title(question: str, titles) -> str:
    """The page to download in full: the one whose title is named in the question (most title words
    first), else the top search hit. A page about the question's subject holds the answer sentence."""
    q = _stems(question)
    named = [t for t in titles if _stems(t) and _stems(t) <= q]
    return max(named, key=lambda t: len(_stems(t))) if named else next(iter(titles))


def retrieve(question: str, semantic: bool = False) -> dict:
    """Returns {"passage": str, "sources": [{"title", "url"}]} or raises WikiError. Uses two requests:
    one search that returns the introductions of the top pages, and one full-text download of the page
    most clearly about the question's subject."""
    pages = {t: x for t, x in search_pages(question).items() if x}
    if not pages:
        raise WikiError("Wikipedia has no page matching this question. Paste a passage yourself instead.")
    for entity in named_entities(question)[:1]:
        text = fetch_page_text(entity)
        if text:
            pages.pop(entity, None)
            pages = {entity: text, **pages}
            break
    else:
        best = _best_title(question, pages)
        full = fetch_page_text(best)
        if full:
            pages[best] = full
    passage = select_passage(question, pages, semantic=semantic)
    if not passage:
        raise WikiError("Found Wikipedia pages but no sentence relevant to the question. Paste a passage yourself.")
    used = [t for t in pages if any(s in passage for s in _clean_sentences(pages[t]))]
    return {"passage": passage, "sources": [{"title": t, "url": page_url(t)} for t in used]}
