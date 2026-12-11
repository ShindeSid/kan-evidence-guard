import numpy as np

from evidence import EvidenceDetector, evidence_features, question_coverage


def test_question_coverage_best_sentence_and_whole_passage():
    passage = "Marie Curie was born in Warsaw. She later moved to Paris to study physics. The prize came in 1903."
    best, whole = question_coverage(passage, "Where was Marie Curie born?")
    assert best == 1.0 and whole == 1.0
    best2, whole2 = question_coverage(passage, "Who composed the Ninth Symphony?")
    assert best2 == 0.0 and whole2 == 0.0


def test_coverage_matches_word_forms():
    best, _ = question_coverage("Marie Curie died in 1934 from aplastic anaemia.", "What did Marie Curie die from?")
    assert best == 1.0


def test_coverage_is_zero_for_empty_inputs():
    assert question_coverage("", "Where was Marie Curie born?") == (0.0, 0.0)
    assert question_coverage("Some text here.", "?") == (0.0, 0.0)


def test_evidence_features_shape_and_independence_from_answers():
    out = evidence_features(["Paris is in France.", "Rome is in Italy."], ["Where is Paris?", "Where is Rome?"])
    assert out.shape == (2, 6)
    # a passage that answers the question looks more relevant than one that does not
    rel = evidence_features(["Paris is the capital of France and sits on the Seine."], ["Where is Paris located?"])[0]
    irrel = evidence_features(["The harbour opens late on Fridays during the festival."], ["Where is Paris located?"])[0]
    assert rel[0] > irrel[0] and rel[2] > irrel[2]


def test_detector_learns_and_round_trips_through_a_dict():
    rng = np.random.default_rng(0)
    ev = rng.integers(0, 2, 600).astype(bool)
    X = rng.normal(size=(600, 6))
    X[:, 4] += 2.0 * ev                     # question coverage separates the classes
    det = EvidenceDetector().fit(X[:400], ev[:400], X[400:], ev[400:])
    acc = (det.has_evidence(X[400:]) == ev[400:]).mean()
    assert acc > 0.8
    again = EvidenceDetector.from_dict(det.to_dict())
    assert np.allclose(det.predict_proba(X[400:]), again.predict_proba(X[400:]))
    assert again.threshold == det.threshold


def test_prior_matched_threshold_flags_the_true_share_as_unverifiable():
    from calibrate_evidence import CODE, tune
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 1000)
    truth = np.where(rng.random(1000) < 0.78, CODE["unverifiable"], CODE["supported"])
    t = tune(p, None, truth)
    assert abs((p < t).mean() - 0.78) < 0.02


def test_source_specific_threshold_is_used_when_present():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 6))
    ev = X[:, 0] + rng.normal(0, 0.3, 200) > 0
    det = EvidenceDetector().fit(X, ev)
    det.threshold = 0.5
    det.thresholds_by_source = {"arxiv": 0.9}
    assert det.has_evidence(X, source="arxiv").sum() < det.has_evidence(X).sum()          # stricter threshold abstains more
    assert np.array_equal(det.has_evidence(X, source="wikipedia"), det.has_evidence(X))   # unknown source falls back to the default
    again = EvidenceDetector.from_dict(det.to_dict())
    assert again.thresholds_by_source == {"arxiv": 0.9}
