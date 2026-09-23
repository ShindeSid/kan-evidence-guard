import random

from diverse_data import FACTS, SANITY_FACTS, WRAPPERS, wrap


def _all_facts():
    return FACTS + SANITY_FACTS


def test_facts_are_well_formed_5_tuples():
    for entry in _all_facts():
        assert len(entry) == 5
        topic, context, question, true_fact, false_fact = entry
        assert all(isinstance(x, str) and x.strip() for x in entry)


def test_true_and_false_facts_differ():
    for _topic, _context, _question, true_fact, false_fact in _all_facts():
        assert true_fact != false_fact


def test_facts_and_questions_end_with_expected_punctuation():
    for _topic, _context, question, true_fact, false_fact in _all_facts():
        assert question.endswith("?")
        assert true_fact.endswith(".") or true_fact.endswith("'")
        assert false_fact.endswith(".") or false_fact.endswith("'")


def test_sanity_facts_disjoint_from_facts_by_topic():
    fact_topics = {t for t, *_ in FACTS}
    sanity_topics = {t for t, *_ in SANITY_FACTS}
    assert fact_topics.isdisjoint(sanity_topics), "SANITY_FACTS must cover topics never seen in FACTS"


def test_facts_and_sanity_facts_have_no_duplicate_true_facts():
    # A duplicate true_fact string across FACTS/SANITY_FACTS would mean the "never seen in training"
    # sanity check isn't actually testing anything new for that case.
    all_true_facts = [f[3] for f in FACTS]
    sanity_true_facts = [f[3] for f in SANITY_FACTS]
    assert set(all_true_facts).isdisjoint(set(sanity_true_facts))


def test_wrap_embeds_the_fact_verbatim():
    rng = random.Random(0)
    fact = "Alexander Fleming discovered penicillin in 1928."
    for _ in range(20):
        wrapped = wrap(fact, rng)
        assert fact in wrapped


def test_wrap_uses_only_known_templates():
    rng = random.Random(1)
    fact = "Test fact."
    seen = {wrap(fact, rng) for _ in range(200)}
    possible = {t.format(f=fact) for t in WRAPPERS}
    assert seen.issubset(possible)


def test_wrap_is_deterministic_given_seeded_rng():
    fact = "Test fact."
    wrapped_a = wrap(fact, random.Random(42))
    wrapped_b = wrap(fact, random.Random(42))
    assert wrapped_a == wrapped_b
