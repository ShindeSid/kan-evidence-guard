"""CPU tests for the retrieval-strategy comparison and the natural-error benchmark. No network, no model download."""
import json

import numpy as np

import eval_natural_errors as ne
import eval_retrieval_variants as rv


class FakeRanker:
    """Scores a sentence by how many question words it shares (stands in for the cross-encoder)."""
    def score(self, question, sentences):
        q = set(question.lower().split())
        return np.array([len(q & set(s.lower().split())) for s in sentences], dtype=float)


PAPERS = [
    {"id": "p1", "title": "A", "summary": "Optical fibres carry light over long distances. The loss of a fibre is measured in decibels per kilometre. Unrelated filler sentence about funding."},
    {"id": "p2", "title": "B", "summary": "Graph networks pass messages between nodes. A fibre bundle is a different object in topology and geometry."},
    {"id": "p3", "title": "C", "summary": "The loss of signal in a fibre is small. Another unrelated sentence about the weather today."},
]


def test_the_or_query_keeps_every_word_and_the_and_query_the_longest_ones():
    q = "What is the attenuation of a single mode optical fibre?"
    assert rv.or_query(q).count(" OR ") == len(rv.question_words(q)) - 1
    words = rv.and_query(q, k=3).replace("all:", "").split(" AND ")
    assert len(words) == 3 and "attenuation" in words and "optical" in words
    assert "what" not in rv.question_words(q) and "the" not in rv.question_words(q)


def test_merge_keeps_the_first_copy_of_each_paper_in_order():
    a, b = [{"id": "x"}, {"id": "y"}], [{"id": "y"}, {"id": "z"}]
    assert [p["id"] for p in rv.merge(a, b)] == ["x", "y", "z"]


def test_join_puts_sentences_back_in_reading_order_and_cuts_at_a_word():
    chosen = [("p2", 1, "Second paper sentence."), ("p1", 2, "Third."), ("p1", 0, "First.")]
    assert rv.join(chosen) == "First. Third. Second paper sentence."
    long = [("p1", 0, "word " * 400)]
    out = rv.join(long)
    assert len(out) <= rv.MAX_PASSAGE_CHARS and not out.endswith("wor")


def test_cross_encoder_selection_takes_the_three_best_sentences():
    passage, used = rv.cross_select("loss of a fibre in decibels", PAPERS, FakeRanker())
    assert "decibels per kilometre" in passage and "loss of signal in a fibre" in passage
    assert "weather" not in passage and "p1" in used


def test_multi_document_selection_takes_one_sentence_from_each_paper():
    passage, used = rv.cross_select("loss of a fibre", PAPERS, FakeRanker(), multi_doc=True)
    assert used == {"p1", "p2", "p3"}
    assert passage.count(".") == 3


def test_the_natural_error_sample_is_balanced_and_reproducible(tmp_path, monkeypatch):
    rows = [{"question": f"q{i}?", "golds": ["a"], "answer": "a" if i % 10 == 0 else "b", "correct": i % 10 == 0} for i in range(400)]
    (tmp_path / "part_000.json").write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(ne, "SRC", tmp_path)
    monkeypatch.setattr(ne, "PER_CLASS", 20)
    s1, s2 = ne.sample(), ne.sample()
    assert [r["question"] for r in s1] == [r["question"] for r in s2]
    assert sum(r["correct"] for r in s1) == 20 and len(s1) == 40
    assert len({r["qid"] for r in s1}) == 40
