"""Retrieval tests. The network is mocked, so these run offline; one test loads the real sentence model."""
import pytest

import arxiv_search
import retrieval
import wiki
from wiki import WikiError

CURIE = (
    "Marie Curie\n\n"
    "Maria Skłodowska Curie was a Polish and naturalised-French physicist and chemist who conducted pioneering research on radioactivity.\n"
    "She died in 1934 from aplastic anaemia likely caused by exposure to radiation.\n"
    "Curie was born in Warsaw and later moved to Paris to study at the Sorbonne.\n"
    "Curie coined the term radioactivity and discovered two new elements during her research.\n"
    "== Awards ==\n"
    "She won the Nobel Prize in Physics in 1903 together with her husband Pierre.\n"
    "== See also ==\n"
    "She died of a completely different thing according to this list entry of fiction.\n"
    "== References ==\n"
    "Smith, J. (2004). Curie: A biography. Oxford University Press. ISBN 0-000-00000-0.\n"
)
OTHER = "Paris is the capital and most populous city of France with a large metropolitan area."

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2404.19756v1</id><title>KAN: Kolmogorov-Arnold
  Networks</title><summary>Inspired by the Kolmogorov-Arnold representation theorem, we propose KANs as alternatives to MLPs.
  KANs have learnable activation functions on edges instead of fixed ones on nodes.</summary></entry>
  <entry><id>http://arxiv.org/abs/0000.0001</id><title>No summary</title><summary></summary></entry>
</feed>"""


def test_clean_sentences_stop_at_references_and_drop_citations():
    sents = wiki._clean_sentences(CURIE)
    assert any("aplastic anaemia" in s for s in sents)
    assert any("Nobel Prize" in s for s in sents)
    assert not any("ISBN" in s or "completely different" in s for s in sents)


def test_sentences_ending_in_a_year_are_kept():
    assert wiki._clean_sentences("Marie Curie won the Nobel Prize for Physics in 1903.") != []


def test_select_passage_picks_the_relevant_sentence():
    passage = wiki.select_passage("What did Marie Curie die from?", {"Marie Curie": CURIE, "Paris": OTHER}, n=1)
    assert "aplastic anaemia" in passage


def test_select_passage_returns_empty_when_nothing_matches():
    assert wiki.select_passage("zzzz qqqq", {"Paris": OTHER}) == ""


def test_stem_matches_word_forms():
    assert wiki._stem("died") == wiki._stem("die") == "die"


def test_retrieve_uses_question_only_and_reports_sources(monkeypatch):
    calls = []
    monkeypatch.setattr(wiki, "search_pages", lambda q, limit=3: calls.append(q) or {"Pierre Curie": "Pierre was a physicist and Nobel laureate in Paris.", "Marie Curie": "Intro only.", "Paris": OTHER})
    monkeypatch.setattr(wiki, "fetch_page_text", lambda t: CURIE)
    out = wiki.retrieve("What did Marie Curie die from?")
    assert calls == ["What did Marie Curie die from?"]
    assert "aplastic anaemia" in out["passage"]
    assert out["sources"][0]["title"] == "Marie Curie"
    assert out["sources"][0]["url"] == "https://en.wikipedia.org/wiki/Marie_Curie"


def test_full_text_is_downloaded_for_the_page_named_in_the_question(monkeypatch):
    fetched = []
    monkeypatch.setattr(wiki, "search_pages", lambda q, limit=3: {"Pierre Curie": "x " * 10, "Marie Curie": "y " * 10})
    monkeypatch.setattr(wiki, "fetch_page_text", lambda t: fetched.append(t) or CURIE)
    wiki.retrieve("What did Marie Curie die from?")
    assert fetched == ["Marie Curie"]


def test_best_title_falls_back_to_top_hit():
    assert wiki._best_title("Who invented the telephone?", {"Telephone": "", "Bell": ""}) == "Telephone"


def test_retrieve_with_no_results_raises(monkeypatch):
    monkeypatch.setattr(wiki, "search_pages", lambda q, limit=3: {})
    with pytest.raises(WikiError, match="no page"):
        wiki.retrieve("asdkjqwe")


def test_wikipedia_uses_two_requests_and_caches(monkeypatch):
    wiki._CACHE.clear()
    seen = []

    def fake_fetch(params):
        seen.append(params.get("generator") or "full")
        if params.get("generator"):
            return {"query": {"pages": [{"title": "Marie Curie", "index": 1, "extract": "Intro."}]}}
        return {"query": {"pages": [{"title": "Marie Curie", "extract": CURIE}]}}

    monkeypatch.setattr(wiki, "_fetch_json", fake_fetch)
    for _ in range(2):
        out = wiki.retrieve("What did Marie Curie die from?")
    assert "aplastic anaemia" in out["passage"]
    assert seen == ["search", "full"]   # second retrieve is served from the cache


def test_network_failure_becomes_wiki_error(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(wiki.urllib.request, "urlopen", boom)
    with pytest.raises(WikiError, match="Could not reach Wikipedia"):
        wiki._get_json({"action": "query", "unique": "offline-test"})


def test_arxiv_parse_feed_skips_empty_entries():
    papers = arxiv_search.parse_feed(ATOM)
    assert len(papers) == 1
    assert papers[0]["title"] == "KAN: Kolmogorov-Arnold Networks"
    assert papers[0]["url"].endswith("2404.19756v1")


def test_arxiv_query_drops_stopwords():
    q = arxiv_search.build_query("What is a Kolmogorov-Arnold Network?")
    assert "all:kolmogorov" in q and "all:arnold" in q and "all:network" in q
    assert "all:what" not in q and "all:is" not in q


def test_arxiv_retrieve(monkeypatch):
    monkeypatch.setattr(arxiv_search, "_fetch", lambda url: ATOM)
    out = arxiv_search.retrieve("What are Kolmogorov-Arnold Networks?")
    assert "learnable activation functions" in out["passage"] or "representation theorem" in out["passage"]
    assert out["sources"][0]["url"].startswith("http://arxiv.org/abs/")


def test_dispatcher_routes_by_source(monkeypatch):
    monkeypatch.setitem(retrieval.SOURCES, "wikipedia", lambda q, semantic=False: {"passage": f"wiki {semantic}", "sources": []})
    monkeypatch.setitem(retrieval.SOURCES, "arxiv", lambda q, semantic=False: {"passage": f"arxiv {semantic}", "sources": []})
    assert retrieval.retrieve("q", "wikipedia")["passage"] == "wiki False"
    assert retrieval.retrieve("q", "arxiv", semantic=True)["passage"] == "arxiv True"


def test_dispatcher_rejects_unknown_source():
    with pytest.raises(WikiError, match="Unknown"):
        retrieval.retrieve("q", "bing")


def test_semantic_ranking_finds_differently_worded_answer():
    from semantic import similarities
    sents = ["The city hosts a large annual film festival every spring.",
             "The scientist passed away in 1934 after a long illness caused by radiation."]
    sims = similarities("How did the scientist die?", sents)
    assert sims[1] > sims[0]


def test_semantic_select_passage_uses_embeddings():
    pages = {"Doc": ("The garden contains many varieties of roses and tulips planted in rows. "
                     "The scientist passed away in 1934 after a long illness caused by radiation. "
                     "The museum opens at nine every morning during the summer months.")}
    passage = wiki.select_passage("How did the scientist die?", pages, n=1, semantic=True)
    assert "passed away" in passage


@pytest.mark.parametrize("question,expected", [
    ("Where was Albert Einstein born?", ["Albert Einstein"]),
    ("Who wrote Romeo and Juliet?", ["Romeo and Juliet"]),
    ("When did World War II end?", ["World War II"]),
    ("Who discovered penicillin?", []),
])
def test_named_entities(question, expected):
    assert wiki.named_entities(question) == expected


def test_named_page_is_used_even_when_search_misses_it(monkeypatch):
    monkeypatch.setattr(wiki, "search_pages", lambda q, limit=3: {"Hans Albert Einstein": "Hans was an engineer who lived in Bern."})
    einstein = "Albert Einstein was born in Ulm in the Kingdom of Wurttemberg in the German Empire on 14 March 1879."
    monkeypatch.setattr(wiki, "fetch_page_text", lambda t: einstein if t == "Albert Einstein" else "")
    out = wiki.retrieve("Where was Albert Einstein born?")
    assert "Ulm" in out["passage"]
    assert out["sources"][0]["title"] == "Albert Einstein"


def test_missing_named_page_falls_back_to_best_search_hit(monkeypatch):
    monkeypatch.setattr(wiki, "search_pages", lambda q, limit=3: {"Penicillin": "Short intro."})
    monkeypatch.setattr(wiki, "fetch_page_text", lambda t: "Penicillin was discovered in 1928 by Alexander Fleming in London." if t == "Penicillin" else "")
    out = wiki.retrieve("Who discovered Penicillin?")
    assert "Fleming" in out["passage"]
