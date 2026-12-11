"""A benchmark for the arXiv retrieval source.

Wikipedia questions were benchmarked with SQuAD. arXiv needs its own test, because the text is different (technical
abstracts) and so is the search. Questions here come from real arXiv abstracts, so the paper that answers each one is known:

  1. fetch     - recent abstracts from many arXiv categories (the public arXiv API, 1 request per 3 seconds)
  2. generate  - Gemini writes, from each abstract: a self-contained question that names the specific method or topic,
                 the gold answer (stated in the abstract), a correct sentence, a plausible wrong sentence, and a short wrong answer
  3. retrieve  - the application's own arXiv retrieval, using the question only, exactly as in the app
  4. assemble  - label each answer by what the retrieved passage states (supported / contradicted / unverifiable) and
                 record whether the paper the question came from was among the retrieved sources

Run:  python build_arxiv_eval.py fetch | generate | retrieve | assemble | all
"""
import json
import logging
import random
import re
import sys
import time

import pandas as pd

import arxiv_search
import build_realistic_data as B
from config import DATA_DIR
from wiki import WikiError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT = DATA_DIR / "arxiv_eval"
PAPERS, QUESTIONS, PASSAGES, EXAMPLES = (OUT / f for f in ("papers.json", "questions.json", "passages.json", "examples.json"))
OUT.mkdir(parents=True, exist_ok=True)
CATEGORIES = ["cs.CL", "cs.LG", "cs.CV", "cs.AI", "stat.ML", "cs.RO", "cs.CR", "physics.optics", "q-bio.NC",
              "cond-mat.mes-hall", "math.OC", "astro-ph.GA", "eess.SP", "econ.EM"]
PER_CATEGORY = 22
SEED = 31
BATCH = 8


def _paper_id(url: str) -> str:
    return re.sub(r"v\d+$", "", url.rsplit("/abs/", 1)[-1])


def fetch():
    import urllib.parse
    rng = random.Random(SEED)
    papers = B._load(PAPERS) or []
    seen = {p["id"] for p in papers}
    for cat in CATEGORIES:
        have = sum(p["category"] == cat for p in papers)
        if have >= PER_CATEGORY:
            continue
        params = {"search_query": f"cat:{cat}", "start": rng.randint(0, 300), "max_results": 40,
                  "sortBy": "submittedDate", "sortOrder": "descending"}
        feed = arxiv_search.parse_feed(arxiv_search._fetch(f"{arxiv_search.API}?{urllib.parse.urlencode(params)}"))
        rng.shuffle(feed)
        for p in feed:
            if have >= PER_CATEGORY:
                break
            pid = _paper_id(p["url"])
            if pid in seen or not (600 <= len(p["summary"]) <= 1900):
                continue
            seen.add(pid)
            papers.append({"id": pid, "title": p["title"], "summary": p["summary"], "url": p["url"], "category": cat})
            have += 1
        B._save(PAPERS, papers)
        logger.info("%s: %d papers (total %d)", cat, have, len(papers))
        time.sleep(4)


def _prompt(batch):
    lines = [
        "Below are numbered arXiv abstracts. For each, return a JSON object with these keys:\n"
        '  "question": one self-contained factual question that can be answered directly from the abstract. It must name the '
        "specific method, system, dataset or phenomenon, so that a search engine could find this paper from the question alone. "
        "Do not refer to 'the paper' or 'the abstract'.\n"
        '  "gold": the short answer (1-6 words), stated in the abstract.\n'
        '  "true": one grammatical sentence that answers the question correctly with the gold answer.\n'
        '  "false": one grammatical sentence that answers confidently with a plausible but FACTUALLY WRONG answer of the same kind.\n'
        '  "false_short": just the wrong answer as a short phrase (1-5 words).\n'
        "Respond with ONLY a JSON array with one object per abstract, in order, no markdown.\n"
    ]
    for i, p in enumerate(batch):
        lines.append(f"{i + 1}. {p['summary']}")
    return "\n".join(lines)


def generate():
    from google import genai
    from google.genai import types
    client = genai.Client(http_options=types.HttpOptions(timeout=90_000))
    papers, done = B._load(PAPERS), B._load(QUESTIONS)
    todo = [p for p in papers if p["id"] not in done]
    logger.info("%d questions already written, %d papers to go", len(done), len(todo))
    for s in range(0, len(todo), BATCH):
        batch = todo[s:s + BATCH]
        for attempt in range(4):
            try:
                text = client.models.generate_content(model=B.GEMINI_MODEL, contents=_prompt(batch)).text.strip()
                if text.startswith("```"):
                    text = re.sub(r"^```(json)?", "", text).rstrip("`").strip()
                arr = json.loads(text)
                if not isinstance(arr, list) or len(arr) != len(batch):
                    raise ValueError("wrong number of items")
                for p, item in zip(batch, arr):
                    if all(isinstance(item.get(k), str) and item[k].strip() for k in ("question", "gold", "true", "false", "false_short")):
                        done[p["id"]] = {k: item[k].strip() for k in ("question", "gold", "true", "false", "false_short")}
                break
            except Exception as e:
                logger.warning("Gemini batch failed (%s): %s", type(e).__name__, str(e)[:120])
                time.sleep(10 * (attempt + 1))
        B._save(QUESTIONS, done)
        logger.info("questions %d/%d", len(done), len(papers))
        time.sleep(3)


def retrieve():
    papers, qs, done = {p["id"]: p for p in B._load(PAPERS)}, B._load(QUESTIONS), B._load(PASSAGES)
    todo = [pid for pid in qs if pid not in done]
    logger.info("%d retrieved, %d to go", len(done), len(todo))
    for n, pid in enumerate(todo, 1):
        result = None
        for attempt in range(4):
            try:
                found = arxiv_search.retrieve(qs[pid]["question"], semantic=True)
                result = {"passage": found["passage"], "sources": found["sources"]}
                break
            except WikiError as e:
                if "no paper" in str(e) or "no sentence" in str(e):
                    result = {"error": str(e)}
                    break
                time.sleep(15)
        done[pid] = result or {"error": "retrieval failed"}
        if n % 10 == 0:
            B._save(PASSAGES, done)
            logger.info("retrieved %d/%d", len(done), len(qs))
        time.sleep(3.5)          # arXiv asks for at most one request every few seconds
    B._save(PASSAGES, done)


def assemble():
    papers, qs, passages = {p["id"]: p for p in B._load(PAPERS)}, B._load(QUESTIONS), B._load(PASSAGES)
    examples, skipped = [], 0
    for i, (pid, q) in enumerate(qs.items()):
        p = passages.get(pid)
        if not p or "passage" not in p:
            skipped += 1
            continue
        evidence = B.supports_answer(p["passage"], q["question"], q["gold"])
        hit = any(_paper_id(s["url"]) == pid for s in p["sources"])
        for kind, text, correct in (("true_sentence", q["true"], True), ("true_short", q["gold"], True),
                                    ("false_sentence", q["false"], False), ("false_short", q["false_short"], False)):
            label = ("supported" if correct else "contradicted") if evidence else "unverifiable"
            examples.append({"qid": i, "title": pid, "split": "test", "pool": "arxiv", "category": papers[pid]["category"],
                             "question": q["question"], "gold": q["gold"], "passage": p["passage"], "answer": text,
                             "kind": kind, "correct": correct, "evidence": evidence, "source_hit": hit, "label": label})
    B._save(EXAMPLES, examples)
    by = pd.DataFrame(examples)
    first = by.groupby("qid").first()
    logger.info("%d examples from %d questions (%d without a passage)", len(examples), by.qid.nunique(), skipped)
    logger.info("correct paper among retrieved sources for %.1f%% of questions; passage states the answer for %.1f%%",
                100 * first.source_hit.mean(), 100 * first.evidence.mean())
    logger.info("\n%s", by.groupby("label").size().to_string())


STAGES = {"fetch": fetch, "generate": generate, "retrieve": retrieve, "assemble": assemble}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (list(STAGES) if which == "all" else [which]):
        STAGES[name]()
