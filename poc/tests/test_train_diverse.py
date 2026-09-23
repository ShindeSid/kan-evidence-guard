import random

import numpy as np

from data import scaled_overlap_feature, scaled_sentence_overlap_feature
from diverse_data import FACTS
from train_diverse import (
    _context_of,
    _question_of,
    add_overlap_features,
    facts_to_examples,
    split_facts,
)


def test_split_facts_covers_all_indices_exactly_once():
    train, val, test = split_facts(seed=42)
    all_idx = [idx for idx, _fact in train] + [idx for idx, _fact in val] + [idx for idx, _fact in test]
    assert sorted(all_idx) == list(range(len(FACTS)))


def test_split_facts_is_deterministic_given_seed():
    train_a, val_a, test_a = split_facts(seed=7)
    train_b, val_b, test_b = split_facts(seed=7)
    assert [i for i, _ in train_a] == [i for i, _ in train_b]
    assert [i for i, _ in val_a] == [i for i, _ in val_b]
    assert [i for i, _ in test_a] == [i for i, _ in test_b]


def test_split_facts_roughly_70_15_15():
    train, val, test = split_facts(seed=42)
    n = len(FACTS)
    assert abs(len(train) / n - 0.70) < 0.02
    assert abs(len(val) / n - 0.15) < 0.02
    assert abs(len(test) / n - 0.15) < 0.02


def test_facts_to_examples_yields_2x_augs_per_fact():
    indexed = list(enumerate(FACTS[:5]))
    rng = random.Random(0)
    examples = facts_to_examples(indexed, n_augs=4, rng=rng, short_forms={})
    assert len(examples) == 5 * 4 * 2


def test_facts_to_examples_labels_and_answer_text_consistent():
    indexed = list(enumerate(FACTS[:5]))
    rng = random.Random(0)
    examples = facts_to_examples(indexed, n_augs=2, rng=rng, short_forms={})
    for e in examples:
        assert e.label in (0, 1)
        assert e.answer_text in e.text
        assert e.text.endswith(e.answer_text)


def test_facts_to_examples_is_balanced():
    indexed = list(enumerate(FACTS))
    rng = random.Random(0)
    examples = facts_to_examples(indexed, n_augs=1, rng=rng, short_forms={})
    pos = sum(e.label for e in examples)
    assert pos == len(examples) - pos


def test_facts_to_examples_uses_short_forms_when_available():
    indexed = [(0, FACTS[0])]
    short_forms = {"0_true": "SHORTTRUE", "0_false": "SHORTFALSE"}
    rng = random.Random(0)
    # Monkeypatch-free: run many augmentations so short forms almost certainly appear at least once
    # given SHORT_FORM_PROB=0.3.
    examples = facts_to_examples(indexed, n_augs=50, rng=rng, short_forms=short_forms)
    answer_texts = {e.answer_text for e in examples}
    assert "SHORTTRUE" in answer_texts
    assert "SHORTFALSE" in answer_texts


def test_context_of_and_question_of_parse_correctly():
    indexed = [(0, FACTS[0])]
    rng = random.Random(0)
    examples = facts_to_examples(indexed, n_augs=1, rng=rng, short_forms={})
    e = examples[0]
    topic, context, question, true_fact, _false_fact = FACTS[0]
    expected_context = f"{context} {true_fact}"
    assert _context_of(e) == expected_context
    assert _question_of(e) == question


def test_add_overlap_features_appends_two_matching_columns():
    indexed = [(0, FACTS[0])]
    rng = random.Random(0)
    examples = facts_to_examples(indexed, n_augs=1, rng=rng, short_forms={})
    n = len(examples)
    fake_embeddings = np.zeros((n, 768), dtype=np.float32)
    X = add_overlap_features(fake_embeddings, examples)
    assert X.shape == (n, 770)
    for i, e in enumerate(examples):
        ctx, q = _context_of(e), _question_of(e)
        assert X[i, 768] == scaled_overlap_feature(ctx, e.answer_text)
        assert X[i, 769] == scaled_sentence_overlap_feature(ctx, q, e.answer_text)
