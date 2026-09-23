from data import (
    best_matching_sentence,
    content_words,
    overlap_feature,
    scaled_overlap_feature,
    scaled_sentence_overlap_feature,
    sentence_overlap_feature,
    split_sentences,
)


def test_content_words_strips_stopwords_and_lowercases():
    words = content_words("The Great WALL of China was built to protect against invasions.")
    assert "wall" in words
    assert "china" in words
    assert "WALL" not in words
    assert "the" not in words
    assert "of" not in words


def test_overlap_feature_perfect_match_is_one():
    context = "Alexander Fleming discovered penicillin in 1928."
    answer = "Alexander Fleming discovered penicillin in 1928."
    assert overlap_feature(context, answer) == 1.0


def test_overlap_feature_no_match_is_zero():
    context = "The Eiffel Tower is located in Paris."
    answer = "Blue whales live in the ocean."
    assert overlap_feature(context, answer) == 0.0


def test_overlap_feature_partial_match():
    context = "Alexander Fleming discovered penicillin in 1928."
    # Shares "discovered"/"penicillin" with context, differs on the entity and year.
    answer = "Louis Pasteur discovered penicillin in 1892."
    score = overlap_feature(context, answer)
    assert 0.0 < score < 1.0


def test_overlap_feature_empty_answer_is_zero():
    assert overlap_feature("Some context.", "") == 0.0


def test_scaled_overlap_feature_maps_range_to_roughly_minus3_to_3():
    assert scaled_overlap_feature("x y z", "") == -3.0  # overlap 0.0 -> -3
    full_match = scaled_overlap_feature("paris is a city", "paris city")
    assert full_match == 3.0  # overlap 1.0 -> 3


def test_split_sentences_splits_on_terminal_punctuation():
    text = "First sentence. Second sentence! Third one?"
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0].startswith("First")
    assert sentences[1].startswith("Second")
    assert sentences[2].startswith("Third")


def test_best_matching_sentence_picks_question_relevant_sentence():
    # Both sentences mention "Marie Curie" by name; only the first shares the question's predicate
    # ("born"), which is what should tip the match -- content_words has no stemming, so this only
    # works when the question's word form appears verbatim in the target sentence.
    context = (
        "Marie Curie was born in Warsaw, Poland, in 1867. "
        "Marie Curie discovered radium and polonium through her research on radioactivity."
    )
    question = "Where was Marie Curie born?"
    sentence = best_matching_sentence(context, question)
    assert "born" in sentence
    assert "Warsaw" in sentence
    assert "radium" not in sentence


def test_best_matching_sentence_falls_back_to_whole_context_when_no_sentences():
    assert best_matching_sentence("", "Any question?") == ""


def test_sentence_overlap_feature_ignores_irrelevant_sentences():
    # The wrong entity ("Pasteur") appears in a sentence about a DIFFERENT, unrelated question, while
    # the sentence actually relevant to the asked question doesn't mention it at all. Whole-context
    # overlap would be fooled by this; sentence-level overlap should not be.
    context = (
        "Marie Curie discovered radium and polonium. Louis Pasteur developed the process of pasteurization."
    )
    question = "Who discovered radium?"
    wrong_answer = "Louis Pasteur discovered radium."
    whole_context_score = overlap_feature(context, wrong_answer)
    sentence_score = sentence_overlap_feature(context, question, wrong_answer)
    assert sentence_score < whole_context_score


def test_scaled_sentence_overlap_feature_matches_unscaled():
    context = "Paris is the capital of France."
    question = "What is the capital of France?"
    answer = "Paris is the capital of France."
    raw = sentence_overlap_feature(context, question, answer)
    scaled = scaled_sentence_overlap_feature(context, question, answer)
    assert scaled == (raw - 0.5) * 6.0
