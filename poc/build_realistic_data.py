"""Build a realistic training/evaluation set from SQuAD.

The first classifier was trained on 176 clean, hand-written facts. Real use is different: the passage is
selected automatically (a few sentences from a larger text, sometimes missing the fact) and the answer is
written by a language model. This script builds data that looks like that:

  1. sample    - real questions with a known gold answer (SQuAD: stable, crowd-checked, from Wikipedia)
  2. passages  - the passage the app's own selection would keep for each question: the question picks its 3 best
                 sentences (semantic ranking) out of a pool of article text. Three pool types imitate retrieval:
                   article  80%  the whole article           (right page; the fact is usually found)
                   hard     15%  the article minus the paragraph that holds the answer (right topic, fact absent)
                   other     5%  a different article          (wrong page)
  3. generate  - Gemini writes a correct sentence, a plausible wrong sentence and a short wrong answer
  4. assemble  - label every answer by what the PASSAGE supports:
        supported     the answer is correct and the passage states the gold answer
        contradicted  the answer is wrong   and the passage states the gold answer
        unverifiable  the passage does not state the gold answer, so it cannot settle the question
     and split by ARTICLE into train / validation / test, so no topic crosses a split.

Each stage saves its progress and resumes where it stopped.

Run:  python build_realistic_data.py download | sample | passages | generate | assemble | all
"""
import json
import logging
import os
import random
import re
import sys
import time

import pandas as pd

from config import DATA_DIR
from data import content_words, split_sentences

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT = DATA_DIR / "realistic"
QUESTIONS = OUT / "questions.json"
PASSAGES = OUT / "passages.json"
ANSWERS = OUT / "answers.json"
EXAMPLES = OUT / "examples.json"
N_QUESTIONS = 1500
SEED = 11
GEMINI_BATCH = 20
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
POOL_MIX = (("article", 0.80), ("hard", 0.15), ("other", 0.05))
_BAD_QUESTION = re.compile(r"\b(passage|paragraph|text above|this article|the author)\b", re.I)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(path, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def gold_in_passage(passage: str, gold: str) -> bool:
    """Does the passage contain the gold answer (ignoring case and punctuation)?"""
    g = _norm(gold)
    return bool(g) and f" {g} " in f" {_norm(passage)} "


def supports_answer(passage: str, question: str, gold: str) -> bool:
    """Does the passage STATE the answer to this question? True when a sentence holds the gold answer and also
    shares words with the question. (The gold string alone is not enough: a stray year or name elsewhere
    in the text would otherwise count as evidence.)"""
    q_words = content_words(question)
    for sent in split_sentences(passage):
        if gold_in_passage(sent, gold) and (len(q_words & content_words(sent)) >= min(2, len(q_words))):
            return True
    return False


# -------------------------------------------------------------- 0. download
SQUAD_URL = "https://huggingface.co/datasets/rajpurkar/squad/resolve/main/plain_text/"


def download():
    """Fetch SQuAD v1.1 (train and validation parquet, about 16 MB) into data/squad/ if it is not there yet."""
    import urllib.request
    (DATA_DIR / "squad").mkdir(parents=True, exist_ok=True)
    for name in ("train-00000-of-00001.parquet", "validation-00000-of-00001.parquet"):
        target = DATA_DIR / "squad" / name
        if not target.exists():
            logger.info("downloading %s", name)
            urllib.request.urlretrieve(SQUAD_URL + name, target)


# ---------------------------------------------------------------- 1. sample
def sample():
    df = pd.read_parquet(DATA_DIR / "squad" / "train-00000-of-00001.parquet")
    paragraphs = {}
    for title, ctx in zip(df["title"], df["context"]):
        paragraphs.setdefault(title, [])
        if ctx not in paragraphs[title]:
            paragraphs[title].append(ctx)
    rng = random.Random(SEED)
    rows = list(zip(df["title"], df["context"], df["question"], df["answers"]))
    rng.shuffle(rows)
    titles = sorted(paragraphs)
    out, seen = [], set()
    for title, ctx, question, answers in rows:
        gold = str(list(answers["text"])[0]).strip()
        qw = question.split()
        if not (5 <= len(qw) <= 22) or not (1 <= len(gold.split()) <= 6) or _BAD_QUESTION.search(question):
            continue
        if question in seen:
            continue
        seen.add(question)
        r, pool, acc = rng.random(), "other", 0.0
        for name, share in POOL_MIX:
            acc += share
            if r < acc:
                pool = name
                break
        other = rng.choice([t for t in titles if t != title]) if pool == "other" else None
        out.append({"id": len(out), "question": question, "gold": gold, "title": title,
                    "para": paragraphs[title].index(ctx), "pool": pool, "other_title": other})
        if len(out) == N_QUESTIONS:
            break
    _save(QUESTIONS, out)
    _save(OUT / "paragraphs.json", paragraphs)
    logger.info("Sampled %d questions from %d articles", len(out), len({q["title"] for q in out}))


# --------------------------------------------------------------- 2. passages
def passages():
    import wiki
    wiki.MAX_CANDIDATES = 200
    questions, paragraphs = _load(QUESTIONS), _load(OUT / "paragraphs.json")
    done = _load(PASSAGES)
    todo = [q for q in questions if str(q["id"]) not in done]
    logger.info("%d passages already built, %d to go", len(done), len(todo))
    for n, q in enumerate(todo, 1):
        if q["pool"] == "other":
            title, paras = q["other_title"], paragraphs[q["other_title"]]
        elif q["pool"] == "hard":
            title, paras = q["title"], [p for i, p in enumerate(paragraphs[q["title"]]) if i != q["para"]]
        else:
            title, paras = q["title"], paragraphs[q["title"]]
        text = wiki.select_passage(q["question"], {title.replace("_", " "): "\n".join(paras)}, n=3, semantic=True)
        done[str(q["id"])] = {"passage": text, "pool": q["pool"]} if text else {"error": "no relevant sentence"}
        if n % 50 == 0:
            _save(PASSAGES, done)
            logger.info("passages %d/%d", len(done), len(questions))
    _save(PASSAGES, done)


# --------------------------------------------------------------- 3. generate
def _prompt(batch):
    lines = [
        "For each numbered question you are given the correct GOLD answer. Return a JSON array with one "
        "object per item, in the same order, with these keys:\n"
        '  "true":  one natural, grammatical sentence that answers the question with the gold answer.\n'
        '  "false": one natural, grammatical sentence that answers the question confidently with a '
        "plausible but FACTUALLY WRONG answer of the same kind as the gold answer (a different person, "
        "place, number, date or thing). Do not hedge and do not say it is wrong.\n"
        '  "false_short": just the wrong answer from "false" as a short phrase (1-5 words, no period).\n'
        "Respond with ONLY the JSON array, no markdown.\n"
    ]
    for i, q in enumerate(batch):
        lines.append(f'{i + 1}. Question: {q["question"]} Gold answer: {q["gold"]}')
    return "\n".join(lines)


def generate():
    from google import genai
    from google.genai import types
    client = genai.Client(http_options=types.HttpOptions(timeout=90_000))   # ms; a hung call must not stall the run
    questions = _load(QUESTIONS)
    done = _load(ANSWERS)
    todo = [q for q in questions if str(q["id"]) not in done]
    logger.info("%d answers already generated, %d to go", len(done), len(todo))
    for s in range(0, len(todo), GEMINI_BATCH):
        batch = todo[s:s + GEMINI_BATCH]
        for attempt in range(4):
            try:
                text = client.models.generate_content(model=GEMINI_MODEL, contents=_prompt(batch)).text.strip()
                if text.startswith("```"):
                    text = re.sub(r"^```(json)?", "", text).rstrip("`").strip()
                arr = json.loads(text)
                if not isinstance(arr, list) or len(arr) != len(batch):
                    raise ValueError("wrong number of items")
                for q, item in zip(batch, arr):
                    if all(isinstance(item.get(k), str) and item[k].strip() for k in ("true", "false", "false_short")):
                        done[str(q["id"])] = {k: item[k].strip() for k in ("true", "false", "false_short")}
                break
            except Exception as e:
                logger.warning("Gemini batch failed (%s): %s", type(e).__name__, str(e)[:120])
                time.sleep(10 * (attempt + 1))
        _save(ANSWERS, done)
        logger.info("generated %d/%d", len(done), len(questions))
        time.sleep(3)


# --------------------------------------------------------------- 4. assemble
def assemble():
    questions, passages_, answers = _load(QUESTIONS), _load(PASSAGES), _load(ANSWERS)
    rng = random.Random(SEED)
    titles = sorted({q["title"] for q in questions})
    rng.shuffle(titles)
    n = len(titles)
    split_of = {t: ("train" if k < 0.70 * n else "val" if k < 0.85 * n else "test") for k, t in enumerate(titles)}
    examples, skipped = [], 0
    for q in questions:
        p, a = passages_.get(str(q["id"])), answers.get(str(q["id"]))
        if not p or "passage" not in p or not a:
            skipped += 1
            continue
        evidence = supports_answer(p["passage"], q["question"], q["gold"])
        for kind, text, correct in (("true_sentence", a["true"], True), ("true_short", q["gold"], True),
                                    ("false_sentence", a["false"], False), ("false_short", a["false_short"], False)):
            label = ("supported" if correct else "contradicted") if evidence else "unverifiable"
            examples.append({"qid": q["id"], "title": q["title"], "split": split_of[q["title"]], "pool": p["pool"],
                             "question": q["question"], "gold": q["gold"], "passage": p["passage"], "answer": text,
                             "kind": kind, "correct": correct, "evidence": evidence, "label": label})
    _save(EXAMPLES, examples)
    by = pd.DataFrame(examples)
    first = by.groupby("qid").first()
    logger.info("Assembled %d examples from %d questions (%d skipped)", len(examples), by.qid.nunique(), skipped)
    logger.info("passage states the answer for %.1f%% of questions", 100 * first.evidence.mean())
    logger.info("by pool type (share with the answer present):\n%s", first.groupby("pool").evidence.mean().round(3).to_string())
    logger.info("\n%s", by.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())


STAGES = {"download": download, "sample": sample, "passages": passages, "generate": generate, "assemble": assemble}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (list(STAGES) if which == "all" else [which]):
        STAGES[name]()
