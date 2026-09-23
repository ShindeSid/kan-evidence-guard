from data import build_splits


def test_no_question_leakage_across_splits():
    splits = build_splits(n_rows=200, seed=1)

    def questions_in(split_examples):
        return {e.text.split("\n")[0] for e in split_examples}  # "Question: ..." line

    train_q = questions_in(splits["train"])
    val_q = questions_in(splits["val"])
    test_q = questions_in(splits["test"])

    assert train_q.isdisjoint(val_q)
    assert train_q.isdisjoint(test_q)
    assert val_q.isdisjoint(test_q)


def test_labels_are_balanced():
    splits = build_splits(n_rows=100, seed=2)
    for name, examples in splits.items():
        pos = sum(e.label for e in examples)
        neg = len(examples) - pos
        assert pos == neg, f"{name} split is not balanced: {pos} vs {neg}"


def test_every_example_has_both_label_values_present():
    splits = build_splits(n_rows=100, seed=3)
    for examples in splits.values():
        labels = {e.label for e in examples}
        assert labels == {0, 1}
