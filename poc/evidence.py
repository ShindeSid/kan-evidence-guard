"""Does the passage hold the answer to the question at all?

The heads decide supported vs contradicted, but only when the passage actually addresses the question. When it
does not (wrong page, or the right page without the fact) the honest verdict is "not enough evidence".

This decision depends only on the PASSAGE and the QUESTION, never on the answer being checked. An earlier version
also read answer-dependent features (overlap, NLI) and scored better on paper, but then the same passage could give
"enough evidence" for a short answer and "not enough" for a longer, wordier one. Six answer-independent numbers feed
a small logistic regression:

  question_coverage_best   share of the question's key words found together in one passage sentence
  question_coverage_all    share found anywhere in the passage
  semantic_best / _mean    sentence-embedding similarity of the question to the passage's sentences
  n_sentences, length      size of the passage
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from data import content_words, split_sentences

# Question words that ask for the answer and so never appear in the passage that holds it.
_ASKING = frozenset("where when why whom whose whether".split())
FEATURES = ["question_coverage_best", "question_coverage_all", "semantic_best", "semantic_mean", "n_sentences", "length"]


def _stem(word: str) -> str:
    """Light suffix stripping, so "die" in a question matches "died" in a passage."""
    for suffix in ("ing", "ed", "es", "s", "d"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _stems(text: str) -> set:
    return {_stem(w) for w in content_words(text)}


def question_coverage(passage: str, question: str):
    """(best single sentence, whole passage): share of the question's key words found."""
    qw = _stems(question) - {_stem(w) for w in _ASKING}
    if not qw:
        return 0.0, 0.0
    best = max((len(qw & _stems(s)) / len(qw) for s in split_sentences(passage)), default=0.0)
    return float(best), float(len(qw & _stems(passage)) / len(qw))


def passage_features(passage: str, question: str, use_semantic: bool = True) -> list:
    best, whole = question_coverage(passage, question)
    sents = split_sentences(passage) or [passage]
    if use_semantic:
        from semantic import similarities
        sim = similarities(question, sents)
        sem_best, sem_mean = float(sim.max()), float(sim.mean())
    else:
        sem_best = sem_mean = 0.0
    return [best, whole, sem_best, sem_mean, float(len(sents)), len(passage) / 800.0]


def evidence_features(passages, questions) -> np.ndarray:
    """(n, 6) answer-independent features. Repeated (passage, question) pairs are computed once."""
    cache, rows = {}, []
    for p, q in zip(passages, questions):
        if (p, q) not in cache:
            cache[(p, q)] = passage_features(p, q)
        rows.append(cache[(p, q)])
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURES))


class EvidenceDetector:
    """Standardised logistic regression with a threshold tuned for balanced accuracy."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.thresholds_by_source = {}
        self.mean = self.std = self.coef = None
        self.intercept = 0.0

    def fit(self, X, evidence, X_val=None, evidence_val=None):
        X = np.asarray(X, dtype=np.float64)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(max_iter=2000).fit((X - self.mean) / self.std, evidence)
        self.coef, self.intercept = lr.coef_[0], float(lr.intercept_[0])
        if X_val is not None:
            p = self.predict_proba(X_val)
            self.threshold = max(np.linspace(0.2, 0.8, 61), key=lambda t: balanced_accuracy_score(evidence_val, p >= t))
        return self

    def predict_proba(self, X) -> np.ndarray:
        z = ((np.asarray(X, dtype=np.float64) - self.mean) / self.std) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def has_evidence(self, X, source: str = None) -> np.ndarray:
        """Whether each passage addresses its question. A source-specific threshold is used when one was calibrated."""
        thr = self.thresholds_by_source.get(source, self.threshold) if source else self.threshold
        return self.predict_proba(X) >= thr

    def to_dict(self) -> dict:
        return {"features": FEATURES, "mean": self.mean.tolist(), "std": self.std.tolist(), "coef": self.coef.tolist(),
                "intercept": self.intercept, "threshold": float(self.threshold),
                "thresholds_by_source": {k: float(v) for k, v in self.thresholds_by_source.items()}}

    @classmethod
    def from_dict(cls, d: dict):
        det = cls(d["threshold"])
        det.thresholds_by_source = dict(d.get("thresholds_by_source", {}))
        det.mean, det.std, det.coef, det.intercept = (np.array(d["mean"]), np.array(d["std"]), np.array(d["coef"]),
                                                      d["intercept"])
        return det
