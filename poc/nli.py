"""Entailment (NLI) features: does the context logically support the answer?

The word-overlap features in data.py only measure shared vocabulary, so an answer that reuses the
context's words but states something different can still look supported. A small pretrained NLI
cross-encoder reads the context and the claim together and returns P(entailment) and P(contradiction),
which is the signal the overlap heuristic was approximating.

The claim is "<question> <answer>": it works for both bare answers ("Paris") and full sentences.
"""
from functools import lru_cache

import numpy as np
import torch

from data import content_words, split_sentences

NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
MAX_LENGTH = 320
BATCH = 16


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    return tok, model, labels["entailment"], labels["contradiction"]


def claim_of(question: str, answer: str) -> str:
    return f"{question.strip()} {answer.strip()}"


@torch.no_grad()
def _score_pairs(premises, hypotheses) -> np.ndarray:
    """(n, 2) float32 array of [P(entailment), P(contradiction)] for each premise/hypothesis pair."""
    tok, model, ent, con = _load()
    out = []
    for s in range(0, len(premises), BATCH):
        enc = tok(list(premises[s:s + BATCH]), list(hypotheses[s:s + BATCH]), return_tensors="pt", padding=True,
                  truncation="only_first", max_length=MAX_LENGTH)
        p = torch.softmax(model(**enc).logits, dim=-1)
        out.append(torch.stack([p[:, ent], p[:, con]], dim=1).numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 2), dtype=np.float32)


def nli_probs(contexts, questions, answers) -> np.ndarray:
    """Passage-level: the whole context is one premise. Long premises tend to come back "neutral"
    because the supporting sentence is a small part of the text."""
    return _score_pairs(contexts, [claim_of(q, a) for q, a in zip(questions, answers)])


TOP_SENTENCES = 8


def _candidate_sentences(context: str, claim: str) -> list:
    """The context's sentences, trimmed to the TOP_SENTENCES that share the most words with the claim
    (all of them when there are fewer), kept in their original order."""
    sents = split_sentences(context) or [context]
    if len(sents) <= TOP_SENTENCES:
        return sents
    words = content_words(claim)
    ranked = sorted(range(len(sents)), key=lambda i: (-len(content_words(sents[i]) & words), i))[:TOP_SENTENCES]
    return [sents[i] for i in sorted(ranked)]


def claim_variants(question: str, answer: str) -> list:
    """Two ways to state the claim. "<question> <answer>" suits bare answers ("Paris"); the answer alone
    suits full sentences, where a question in front confuses the NLI model. Neither wording is reliably
    better, so both are tried and the stronger result is kept."""
    variants = [claim_of(question, answer)]
    if len(answer.split()) >= 3:
        variants.append(answer.strip())
    return variants


def nli_probs_sentence(contexts, questions, answers) -> np.ndarray:
    """Sentence-level: each context sentence is its own premise, and each claim wording is tried. The
    answer gets the best entailment and the strongest contradiction found in ANY sentence, so one
    sentence that states the fact is enough, however much unrelated text surrounds it.
    Returns (n, 2): [max P(entail), max P(contradict)]."""
    premises, hypotheses, owner = [], [], []
    for i, (c, q, a) in enumerate(zip(contexts, questions, answers)):
        for sent in _candidate_sentences(c, claim_of(q, a)):
            for claim in claim_variants(q, a):
                premises.append(sent)
                hypotheses.append(claim)
                owner.append(i)
    scores = _score_pairs(premises, hypotheses)
    out = np.zeros((len(contexts), 2), dtype=np.float32)
    owner = np.asarray(owner, dtype=int)
    for i in range(len(contexts)):
        rows = scores[owner == i]
        if len(rows):
            out[i] = rows.max(axis=0)
    return out


MODES = ("passage", "sentence")


def nli_raw(contexts, questions, answers, mode: str = "passage") -> np.ndarray:
    """(n, 2) [P(entail), P(contradict)] using the named aggregation mode."""
    if mode not in MODES:
        raise ValueError(f"unknown NLI mode {mode!r}; expected one of {MODES}")
    fn = nli_probs_sentence if mode == "sentence" else nli_probs
    return fn(contexts, questions, answers)


def nli_features(contexts, questions, answers, mode: str = "passage") -> np.ndarray:
    """The two scaled NLI input columns for the heads, using the named aggregation mode."""
    return scale_nli(nli_raw(contexts, questions, answers, mode))


def scale_nli(p: np.ndarray) -> np.ndarray:
    """Same (x - 0.5) * 6 scaling as the overlap features, so all extra inputs share a range."""
    return ((p - 0.5) * 6.0).astype(np.float32)
