import numpy as np

from build_realistic_data import gold_in_passage
from kan_poc_experiments import ablation_effects, question_split, temperature_scale
from train_realistic import fit_evidence_threshold, three_way


def test_gold_in_passage_ignores_case_and_punctuation():
    assert gold_in_passage("He was born in Ajaccio, Corsica, in 1769.", "ajaccio")
    assert gold_in_passage("The yield was 20 episodes.", "20")
    assert not gold_in_passage("The yield was 200 episodes.", "20")       # whole-word match only
    assert not gold_in_passage("", "Paris")
    assert not gold_in_passage("Paris is a city.", "")


def test_question_split_never_mixes_a_question():
    qid = np.repeat(np.arange(50), 3)
    tr, va, te = question_split(qid, seed=1)
    sets = [set(qid[i]) for i in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(tr) + len(va) + len(te) == len(qid)
    assert sorted(len(s) for s in sets) == [10, 10, 30]


def test_question_split_is_reproducible_and_seed_dependent():
    qid = np.repeat(np.arange(40), 2)
    a1, _, _ = question_split(qid, seed=3)
    a2, _, _ = question_split(qid, seed=3)
    b, _, _ = question_split(qid, seed=4)
    assert np.array_equal(a1, a2) and not np.array_equal(a1, b)


def test_evidence_threshold_separates_scores():
    scores = np.array([0.05, 0.1, 0.15, 0.9, 0.95, 0.99])
    evidence = np.array([False, False, False, True, True, True])
    t, bal = fit_evidence_threshold(scores, evidence)
    assert 0.15 < t <= 0.9 and bal == 1.0


def test_three_way_verdict():
    p_wrong = np.array([0.1, 0.9, 0.9, 0.1])
    ev = np.array([0.9, 0.9, 0.1, 0.1])
    assert three_way(p_wrong, ev, 0.5).tolist() == [0, 1, 2, 2]


def test_temperature_scaling_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400).astype(float)
    z = (2 * y - 1) * 8 + rng.normal(0, 8, 400)            # confident but often wrong
    scaled = temperature_scale(z, y, z)
    assert np.abs(scaled).mean() < np.abs(z).mean()


def test_ablation_effect_of_a_linear_model_is_weight_times_value():
    w = np.array([1.0, -2.0, 0.5, 3.0])
    F4 = np.random.default_rng(0).normal(size=(10, 4))
    eff = ablation_effects(lambda X: X @ w, F4)
    assert np.allclose(eff, F4 * w)


def test_supports_answer_needs_the_answer_in_a_sentence_about_the_question():
    from build_realistic_data import supports_answer
    passage = "The company was founded in 1925. Its headquarters moved to Berlin after the war. Sales rose in 1925 too."
    assert supports_answer(passage, "Where did the company headquarters move after the war?", "Berlin")
    # the gold string appears, but only in a sentence that has nothing to do with the question
    assert not supports_answer(passage, "Where did the company headquarters move after the war?", "1925")
    assert not supports_answer("Totally unrelated text about gardens and tulips grown in rows.", "Who founded the company?", "Smith")


def test_report_builds_from_the_saved_results():
    import pytest
    from config import ROOT
    if not (ROOT / "results" / "kan_poc" / "experiments_accuracy.json").exists():
        pytest.skip("KAN proof-of-concept results not generated yet")
    import kan_poc_report
    out = kan_poc_report.build()
    text = out.read_text(encoding="utf-8")
    assert "Summary of claims" in text and "Limits of these results" in text
    assert "Supported" in text and "Not supported" in text      # verdicts are computed, not all one way
