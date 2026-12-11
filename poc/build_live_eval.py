"""A held-out benchmark of the real pipeline: question -> LIVE Wikipedia retrieval -> answer -> score.

The training data (build_realistic_data.py) selects passages from SQuAD article text. The app instead fetches
them live from Wikipedia, so this benchmark checks that the classifier transfers. Questions come from the
SQuAD VALIDATION split (articles never used in training); the passage is fetched by the app's own retrieval,
using the question only; labels come from the SQuAD gold answer exactly as in training.

Run:  python build_live_eval.py sample | extend | retrieve | generate | assemble | all
"""
import json
import logging
import random
import sys
import time

import pandas as pd

import build_realistic_data as B
from config import DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT = DATA_DIR / "live_eval"
QUESTIONS, PASSAGES, ANSWERS, EXAMPLES = (OUT / f for f in ("questions.json", "passages.json", "answers.json", "examples.json"))
OUT.mkdir(parents=True, exist_ok=True)
N_QUESTIONS = 220
SEED = 23


def sample():
    if QUESTIONS.exists():           # never overwrite a benchmark that models have already been scored on
        logger.info("%s already exists; use 'extend' to add questions", QUESTIONS.name)
        return
    df = pd.read_parquet(DATA_DIR / "squad" / "validation-00000-of-00001.parquet")
    rng = random.Random(SEED)
    rows = list(zip(df["title"], df["question"], df["answers"]))
    rng.shuffle(rows)
    out, seen_titles, per_title = [], set(), {}
    for title, question, answers in rows:
        gold = str(list(answers["text"])[0]).strip()
        qw = question.split()
        if not (5 <= len(qw) <= 22) or not (1 <= len(gold.split()) <= 6) or B._BAD_QUESTION.search(question):
            continue
        if per_title.get(title, 0) >= 4:       # spread over many articles
            continue
        per_title[title] = per_title.get(title, 0) + 1
        out.append({"id": len(out), "question": question, "gold": gold, "title": title})
        if len(out) == N_QUESTIONS:
            break
    B._save(QUESTIONS, out)
    logger.info("Sampled %d validation questions from %d articles", len(out), len({q["title"] for q in out}))


def extend(n_total: int = 560, per_title_cap: int = 12):
    """Add questions to the existing benchmark WITHOUT touching it. The original questions are marked
    batch="original" (the evidence threshold was calibrated on them); every added question is batch="extension",
    so results on the extension are a clean held-out test: nothing about it influenced any model or threshold."""
    questions = B._load(QUESTIONS)
    for q in questions:
        q.setdefault("batch", "original")
    seen = {q["question"] for q in questions}
    per_title = {}
    for q in questions:
        per_title[q["title"]] = per_title.get(q["title"], 0) + 1
    df = pd.read_parquet(DATA_DIR / "squad" / "validation-00000-of-00001.parquet")
    rng = random.Random(SEED + 1)
    rows = list(zip(df["title"], df["question"], df["answers"]))
    rng.shuffle(rows)
    for title, question, answers in rows:
        if len(questions) >= n_total:
            break
        gold = str(list(answers["text"])[0]).strip()
        if not (5 <= len(question.split()) <= 22) or not (1 <= len(gold.split()) <= 6) or B._BAD_QUESTION.search(question):
            continue
        if question in seen or per_title.get(title, 0) >= per_title_cap:
            continue
        seen.add(question)
        per_title[title] = per_title.get(title, 0) + 1
        questions.append({"id": len(questions), "question": question, "gold": gold, "title": title, "batch": "extension"})
    B._save(QUESTIONS, questions)
    logger.info("Benchmark now has %d questions (%d original, %d extension) from %d articles", len(questions),
                sum(q["batch"] == "original" for q in questions), sum(q["batch"] == "extension" for q in questions),
                len({q["title"] for q in questions}))


def retrieve():
    import wiki
    questions, done = B._load(QUESTIONS), B._load(PASSAGES)
    todo = [q for q in questions if str(q["id"]) not in done]
    logger.info("%d already retrieved, %d to go", len(done), len(todo))
    for n, q in enumerate(todo, 1):
        result = None
        for attempt in range(4):
            try:
                found = wiki.retrieve(q["question"], semantic=True)
                result = {"passage": found["passage"], "sources": found["sources"]}
                break
            except wiki.WikiError as e:
                if "no page" in str(e) or "no sentence" in str(e):
                    result = {"error": str(e)}
                    break
                time.sleep(20)
        done[str(q["id"])] = result or {"error": "retrieval failed"}
        if n % 10 == 0:
            B._save(PASSAGES, done)
            logger.info("retrieved %d/%d", len(done), len(questions))
        time.sleep(2)
    B._save(PASSAGES, done)


def generate():
    B.QUESTIONS, B.ANSWERS = QUESTIONS, ANSWERS      # reuse the Gemini stage on this question set
    B.generate()


def assemble():
    questions, passages, answers = B._load(QUESTIONS), B._load(PASSAGES), B._load(ANSWERS)
    examples, skipped = [], 0
    for q in questions:
        p, a = passages.get(str(q["id"])), answers.get(str(q["id"]))
        if not p or "passage" not in p or not a:
            skipped += 1
            continue
        evidence = B.supports_answer(p["passage"], q["question"], q["gold"])
        for kind, text, correct in (("true_sentence", a["true"], True), ("true_short", q["gold"], True),
                                    ("false_sentence", a["false"], False), ("false_short", a["false_short"], False)):
            label = ("supported" if correct else "contradicted") if evidence else "unverifiable"
            examples.append({"qid": q["id"], "title": q["title"], "split": "test", "pool": "live", "batch": q.get("batch", "original"),
                             "question": q["question"], "gold": q["gold"], "passage": p["passage"], "answer": text,
                             "kind": kind, "correct": correct, "evidence": evidence, "label": label})
    B._save(EXAMPLES, examples)
    by = pd.DataFrame(examples)
    first = by.groupby("qid").first()
    logger.info("%d examples from %d questions (%d skipped); live passage states the answer for %.1f%%",
                len(examples), by.qid.nunique(), skipped, 100 * first.evidence.mean())
    logger.info("\n%s", by.groupby("label").size().to_string())


STAGES = {"sample": sample, "extend": extend, "retrieve": retrieve, "generate": generate, "assemble": assemble}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (["sample", "retrieve", "generate", "assemble"] if which == "all" else [which]):
        STAGES[name]()
