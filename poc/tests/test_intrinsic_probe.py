import pytest

import intrinsic_probe as ip


@pytest.mark.parametrize("answer,golds,expected", [
    ("18", ["eighteen years old"], True),          # number word in the gold answer
    ("1967", ["1967 model year"], True),           # answer is a whole-word part of a longer gold answer
    ("five", ["5"], True),
    ("Ruth Bader Ginsburg", ["Ruth Bader Ginsburg"], True),
    ("The Undertaker", ["The undertaker"], True),  # case and articles ignored
    ("monster", ["zombie"], False),
    ("1", ["five"], False),
    ("1", ["1967"], False),                        # whole words only
    ("The Undertaker", ["John Cena"], False),
    ("", ["x"], False),
    ("a", ["a person"], False),                    # a one-letter answer is not accepted
])
def test_answer_scoring(answer, golds, expected):
    assert ip.is_correct(answer, golds) is expected


def test_normalize_handles_punctuation_hyphens_and_numbers():
    assert ip.normalize("Twenty-One Pilots!") == "20 1 pilots"
    assert ip.normalize("The  U.S. Open") == "us open"


def test_prompt_is_few_shot_and_ends_at_the_answer_slot():
    p = ip.build_prompt("Who wrote it?", [("Q one?", "A one"), ("Q two?", "A two")])
    assert p.startswith("Question: Q one?\nAnswer: A one\n\n")
    assert p.endswith("Question: Who wrote it?\nAnswer:")


def test_split_is_disjoint_complete_and_reproducible():
    tr, va, te = ip.split(100, seed=3)
    assert len(set(tr) | set(va) | set(te)) == 100 and not (set(tr) & set(va)) and not (set(va) & set(te))
    assert [list(x) for x in ip.split(100, seed=3)] == [list(tr), list(va), list(te)]


def test_questions_exclude_time_sensitive_ones_and_have_gold_answers():
    rows, shots = ip.load_questions()
    assert len(shots) == 5 and rows
    assert not any(ip._TIME_SENSITIVE.search(r["question"]) for r in rows)
    assert all(r["golds"] for r in rows) and all(r["question"].endswith("?") for r in rows)
