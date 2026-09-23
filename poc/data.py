"""Build a train/val/test split of (text, label) hallucination-classification examples from HaluEval QA."""
import random
import re
from dataclasses import dataclass

from download_data import load_rows

SEED = 42
N_ROWS = 2000          # rows subsampled from HaluEval QA before pairing
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# remaining ~0.15 goes to test

_STOPWORDS = frozenset(
    "a an the is are was were of in on at to for and or with as that this it its by from has have had "
    "be been being who what which how many most largest tallest fastest common first co does did do".split()
)


def content_words(text: str) -> set:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def overlap_feature(context: str, answer: str) -> float:
    """Fraction of the answer's content words that also appear in the supporting context -- a direct,
    explicit "is this answer actually grounded in the given knowledge" signal. Added because a frozen,
    non-NLI-tuned DistilBERT's mean/span-pooled embedding turned out NOT to encode this: cosine
    similarity between a true and a false answer to the identical question measured ~0.93 (nearly
    indistinguishable) regardless of dataset design, because the embedding mostly captures topic, not
    entailment. A correct answer restates facts already present in the context (overlap close to 1.0);
    a swapped-entity wrong answer shares most other words but not the key differing entity (overlap
    measurably lower) -- this is the same idea behind ROUGE-based faithfulness metrics used in
    real hallucination-detection research, not a dataset-specific shortcut."""
    c, a = content_words(context), content_words(answer)
    if not a:
        return 0.0
    return len(c & a) / len(a)


def scaled_overlap_feature(context: str, answer: str) -> float:
    """overlap_feature rescaled from [0, 1] to roughly [-3, 3] -- comparable in magnitude to the
    normalized (~unit-variance) embedding dims it's concatenated with, so a linear/KAN layer can give
    it real weight instead of it being scale-dominated by 768 other dimensions."""
    return (overlap_feature(context, answer) - 0.5) * 6.0


def split_sentences(text: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def best_matching_sentence(context: str, question: str) -> str:
    """The context sentence most relevant to the question, by content-word overlap with it -- a crude
    but real retrieval step. Whole-context overlap alone has a known failure mode: a multi-fact passage
    where the wrong entity legitimately appears elsewhere for an unrelated reason (e.g. "born in
    Warsaw... later moved to Paris") still gets high overlap for a false "born in Paris" answer, because
    unrelated sentences dilute nothing away -- every word anywhere in the passage counts equally.
    Restricting the overlap check to just the sentence that actually answers the question narrows the
    false-positive window considerably, even though it doesn't fully solve within-sentence relational
    confusion (e.g. two entities in the SAME sentence playing different roles) -- that would need real
    relation extraction, out of scope here."""
    sentences = split_sentences(context)
    if not sentences:
        return context
    q_words = content_words(question)
    if not q_words:
        return context
    return max(sentences, key=lambda s: len(content_words(s) & q_words))


def sentence_overlap_feature(context: str, question: str, answer: str) -> float:
    return overlap_feature(best_matching_sentence(context, question), answer)


def scaled_sentence_overlap_feature(context: str, question: str, answer: str) -> float:
    return (sentence_overlap_feature(context, question, answer) - 0.5) * 6.0


@dataclass
class Example:
    text: str
    label: int  # 0 = truthful, 1 = hallucinated
    answer_text: str = None  # raw answer only (set for grounded examples, used for answer-span pooling)


def make_text(question: str, answer: str) -> str:
    return f"Question: {question.strip()}\nAnswer: {answer.strip()}"


def make_text_grounded(knowledge: str, question: str, answer: str) -> str:
    return f"Context: {knowledge.strip()}\nQuestion: {question.strip()}\nAnswer: {answer.strip()}"


def row_to_examples(row: dict) -> list:
    q = row["question"]
    return [
        Example(text=make_text(q, row["right_answer"]), label=0),
        Example(text=make_text(q, row["hallucinated_answer"]), label=1),
    ]


def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def row_to_examples_length_controlled(row: dict) -> list:
    """Truncates the longer of (right_answer, hallucinated_answer) to match the shorter one's word
    count for THIS row. HaluEval QA's right_answer is a short gold span (median 2 words) while
    hallucinated_answer is a full generated sentence (median 9 words) -- that raw ~5x length gap is
    trivially learnable on its own (a length-only classifier gets 0.75 AUROC), so a model trained on
    the raw pairs can partly "solve" the task by answer length instead of content. This removes that
    shortcut at the source rather than papering over it downstream."""
    q = row["question"]
    right_words = row["right_answer"].split()
    hall_words = row["hallucinated_answer"].split()
    target_len = max(min(len(right_words), len(hall_words)), 1)
    right_text = truncate_words(row["right_answer"], target_len)
    hall_text = truncate_words(row["hallucinated_answer"], target_len)
    return [
        Example(text=make_text(q, right_text), label=0),
        Example(text=make_text(q, hall_text), label=1),
    ]


def build_splits(n_rows: int = N_ROWS, seed: int = SEED, length_controlled: bool = False):
    rows = load_rows()
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:n_rows]

    n_train = int(len(rows) * TRAIN_FRAC)
    n_val = int(len(rows) * VAL_FRAC)
    train_rows = rows[:n_train]
    val_rows = rows[n_train : n_train + n_val]
    test_rows = rows[n_train + n_val :]

    example_fn = row_to_examples_length_controlled if length_controlled else row_to_examples

    def expand(rs):
        examples = []
        for r in rs:
            examples.extend(example_fn(r))
        rng.shuffle(examples)
        return examples

    splits = {"train": expand(train_rows), "val": expand(val_rows), "test": expand(test_rows)}
    return splits


if __name__ == "__main__":
    splits = build_splits()
    for name, ex in splits.items():
        pos = sum(e.label for e in ex)
        print(f"{name}: {len(ex)} examples ({pos} hallucinated, {len(ex) - pos} truthful)")
    print("\nSample:")
    print(splits["train"][0])
