import numpy as np

from nli import claim_of, nli_probs, scale_nli

CTX = "Penicillin was discovered by Alexander Fleming in 1928, when he noticed mold killing bacteria."


def test_claim_joins_question_and_answer():
    assert claim_of(" Who discovered penicillin? ", " Alexander Fleming ") == "Who discovered penicillin? Alexander Fleming"


def test_supported_answer_is_entailed_and_contradicting_one_is_not():
    q = "Who discovered penicillin?"
    p = nli_probs([CTX, CTX], [q, q], ["Alexander Fleming", "Marie Curie"])
    assert p.shape == (2, 2) and p.dtype == np.float32
    assert p[0, 0] > 0.5 > p[1, 0]
    assert p[1, 1] > 0.5 > p[0, 1]


def test_probabilities_are_valid():
    p = nli_probs([CTX], ["Who discovered penicillin?"], ["Alexander Fleming"])
    assert ((p >= 0) & (p <= 1)).all()


def test_empty_input_returns_empty_array():
    assert nli_probs([], [], []).shape == (0, 2)


def test_scale_matches_overlap_feature_range():
    s = scale_nli(np.array([[0.0, 1.0], [0.5, 0.5]], dtype=np.float32))
    assert s.tolist() == [[-3.0, 3.0], [0.0, 0.0]]


# ---- sentence-level NLI ----
from nli import _candidate_sentences, claim_variants, nli_features, nli_probs_sentence  # noqa: E402

LONG_CTX = ("The harbour district is busy in summer and attracts many tourists every year. "
            "Penicillin was discovered in 1928 by the Scottish physician Alexander Fleming. "
            "Several museums in the city open late on Fridays during the festival season.")


def test_claim_variants_adds_answer_only_wording_for_sentences():
    assert claim_variants("Who discovered penicillin?", "Alexander Fleming") == ["Who discovered penicillin? Alexander Fleming"]
    v = claim_variants("Who discovered penicillin?", "Alexander Fleming discovered penicillin.")
    assert v == ["Who discovered penicillin? Alexander Fleming discovered penicillin.", "Alexander Fleming discovered penicillin."]


def test_candidate_sentences_keeps_all_when_few():
    assert len(_candidate_sentences(LONG_CTX, "Who discovered penicillin?")) == 3


def test_candidate_sentences_trims_to_best_matches_in_order():
    filler = " ".join(f"Filler sentence number {i} says nothing useful here." for i in range(20))
    ctx = filler + " Penicillin was discovered by Alexander Fleming in 1928. " + filler
    kept = _candidate_sentences(ctx, "Who discovered penicillin? Alexander Fleming")
    assert len(kept) == 8 and any("Fleming" in s for s in kept)


def test_sentence_level_finds_fact_buried_in_unrelated_text():
    q = "Who discovered penicillin?"
    p = nli_probs_sentence([LONG_CTX, LONG_CTX], [q, q], ["Alexander Fleming discovered penicillin.", "Marie Curie discovered penicillin."])
    assert p.shape == (2, 2)
    assert p[0, 0] > 0.8 > 0.2 > p[1, 0]
    assert p[1, 1] > 0.5


def test_nli_features_modes_have_same_shape_and_reject_unknown():
    args = ([CTX], ["Who discovered penicillin?"], ["Alexander Fleming"])
    assert nli_features(*args, mode="passage").shape == nli_features(*args, mode="sentence").shape == (1, 2)
    import pytest
    with pytest.raises(ValueError):
        nli_features(*args, mode="paragraph")
