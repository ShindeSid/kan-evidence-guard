"""Does stronger retrieval fix the arXiv bottleneck (the passage states the answer for only about 57% of the questions)?

Candidate papers are fetched once per question from the arXiv API and cached; every strategy below then ranks the same
candidates, so the comparison is paired and costs no extra requests.

  baseline          the application's retrieval: 5 papers (OR of the question words), hybrid keyword + embedding ranking, 3 sentences
  wide pool         the same ranking over the 15 best papers
  cross-encoder     all sentences of the 15 papers re-ranked by a cross-encoder trained for passage ranking (ms-marco MiniLM)
  multi-document    the best sentence of each of the three best papers (evidence aggregated across documents)
  two queries       the OR query and a stricter AND query over the longest words, candidate pools merged, then cross-encoder ranking

Measured per strategy, on the 308 questions of the arXiv benchmark: the share of passages that state the gold answer, and the share that
contain a sentence from the paper the question came from. An upper bound shows how often the answer is in the candidate pool at all.

Run:  python eval_retrieval_variants.py fetch     (about 35 minutes: one request every 3.5 s)
      python eval_retrieval_variants.py eval
Output: results/kan_poc/retrieval_variants.json
"""
import json
import logging
import re
import sys
import time
import urllib.parse

import numpy as np
import torch

import arxiv_search
import build_realistic_data as B
from build_arxiv_eval import PAPERS, QUESTIONS, _paper_id
from config import DATA_DIR, ROOT
from wiki import MAX_PASSAGE_CHARS, _STOP, WikiError, _clean_sentences, select_passage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CACHE = DATA_DIR / "arxiv_eval" / "retrieval_cache.json"
OUT = ROOT / "results" / "kan_poc" / "retrieval_variants.json"
POOL = 15
N_SENT = 3
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def question_words(question: str) -> list:
    return list(dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in _STOP and len(w) > 2))


def or_query(question: str) -> str:
    return " OR ".join(f"all:{w}" for w in question_words(question))


def and_query(question: str, k: int = 5) -> str:
    """Stricter query: the k longest words (long words are the most specific) must all appear."""
    words = sorted(question_words(question), key=lambda w: (-len(w), w))[:k]
    return " AND ".join(f"all:{w}" for w in words)


# ------------------------------------------------------------------ fetching (cached)
def fetch():
    qs = B._load(QUESTIONS)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    todo = [(pid, kind) for pid in qs for kind in ("or", "and") if f"{pid}|{kind}" not in cache]
    logger.info("%d requests cached, %d to go", len(cache), len(todo))
    for n, (pid, kind) in enumerate(todo, 1):
        q = qs[pid]["question"]
        query = or_query(q) if kind == "or" else and_query(q)
        params = {"search_query": query, "start": 0, "max_results": POOL, "sortBy": "relevance"}
        papers = None
        for attempt in range(4):
            try:
                papers = arxiv_search.parse_feed(arxiv_search._fetch(f"{arxiv_search.API}?{urllib.parse.urlencode(params)}"))
                break
            except WikiError:
                time.sleep(15)
        cache[f"{pid}|{kind}"] = [{"id": _paper_id(p["url"]), "title": p["title"], "summary": p["summary"]} for p in (papers or [])]
        if n % 20 == 0:
            CACHE.write_text(json.dumps(cache), encoding="utf-8")
            logger.info("fetched %d/%d", n, len(todo))
        time.sleep(3.5)
    CACHE.write_text(json.dumps(cache), encoding="utf-8")


# ------------------------------------------------------------------ strategies
class Ranker:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(CROSS_ENCODER)
        self.model = AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER).eval()

    @torch.no_grad()
    def score(self, question, sentences):
        out = []
        for s in range(0, len(sentences), 32):
            enc = self.tok([question] * len(sentences[s:s + 32]), sentences[s:s + 32], return_tensors="pt", padding=True, truncation=True, max_length=256)
            out.append(self.model(**enc).logits.squeeze(-1).numpy())
        return np.concatenate(out) if out else np.zeros(0)


def join(chosen):
    """chosen: [(paper_id, order, sentence)] -> passage in reading order, cut like the application cuts it."""
    passage = " ".join(s for _p, _o, s in sorted(chosen, key=lambda t: (t[0], t[1])))
    return passage[:MAX_PASSAGE_CHARS].rsplit(" ", 1)[0] if len(passage) > MAX_PASSAGE_CHARS else passage


def sentence_rows(papers):
    return [(p["id"], i, s) for p in papers for i, s in enumerate(_clean_sentences(p["summary"]))]


def keyword_select(question, papers):
    """The application's own ranking (keyword + embedding hybrid) over the given papers; returns (passage, paper ids used)."""
    passage = select_passage(question, {p["title"]: p["summary"] for p in papers}, semantic=True)
    used = {p["id"] for p in papers if any(s in passage for s in re.split(r"(?<=[.!?])\s+", p["summary"]))}
    return passage, used


def cross_select(question, papers, ranker, multi_doc=False):
    rows = sentence_rows(papers)
    if not rows:
        return "", set()
    sc = ranker.score(question, [r[2] for r in rows])
    if multi_doc:
        best = {}
        for (pid, i, s), v in zip(rows, sc):
            if pid not in best or v > best[pid][0]:
                best[pid] = (v, (pid, i, s))
        chosen = [t[1] for t in sorted(best.values(), key=lambda t: -t[0])[:N_SENT]]
    else:
        chosen = [rows[j] for j in np.argsort(-sc)[:N_SENT]]
    return join(chosen), {c[0] for c in chosen}


def merge(a, b):
    seen, out = set(), []
    for p in a + b:
        if p["id"] not in seen:
            seen.add(p["id"])
            out.append(p)
    return out


# ------------------------------------------------------------------ evaluation
def evaluate():
    papers = {p["id"]: p for p in B._load(PAPERS)}
    qs = B._load(QUESTIONS)
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    stored = B._load(DATA_DIR / "arxiv_eval" / "passages.json")
    ranker = Ranker()
    names = ["baseline (5 papers, keyword + embedding)", "wide pool (15 papers, same ranking)", "cross-encoder over 15 papers",
             "multi-document (best sentence of 3 papers)", "two queries merged + cross-encoder"]
    hit = {n: [] for n in names}
    ans = {n: [] for n in names}
    bound, pool_hit, qid_order, cats = [], [], [], []
    for pid, q in qs.items():
        orp, andp = cache.get(f"{pid}|or", []), cache.get(f"{pid}|and", [])
        if not orp:
            continue
        runs = {names[0]: keyword_select(q["question"], orp[:5]), names[1]: keyword_select(q["question"], orp),
                names[2]: cross_select(q["question"], orp, ranker), names[3]: cross_select(q["question"], orp, ranker, multi_doc=True),
                names[4]: cross_select(q["question"], merge(orp, andp), ranker)}
        for n, (passage, used) in runs.items():
            ans[n].append(bool(passage) and B.supports_answer(passage, q["question"], q["gold"]))
            hit[n].append(pid in used)
        allp = merge(orp, andp)
        bound.append(any(B.supports_answer(s, q["question"], q["gold"]) for _p, _o, s in sentence_rows(allp)) or
                     B.supports_answer(" ".join(p["summary"] for p in allp[:6]), q["question"], q["gold"]))
        pool_hit.append(any(p["id"] == pid for p in allp))
        qid_order.append(pid)
        cats.append(papers[pid]["category"])
    n = len(qid_order)
    base = np.array(ans[names[0]])
    rng = np.random.default_rng(0)

    def diff_ci(v):
        d = np.array(v, dtype=float) - base
        bs = [d[rng.integers(0, n, n)].mean() for _ in range(5000)]
        return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res = {"n_questions": n, "pool": POOL, "stored_baseline": {"answer_in_passage": float(np.mean([B.supports_answer(stored[p]["passage"], qs[p]["question"], qs[p]["gold"])
                                                                                                    for p in qid_order if p in stored and "passage" in stored[p]]))},
           "answer_in_candidate_pool": float(np.mean(bound)), "correct_paper_in_pool": float(np.mean(pool_hit)), "strategies": {}}
    hard = np.array([c in ("cs.LG", "stat.ML", "econ.EM") for c in cats])
    for name in names:
        a, h = np.array(ans[name]), np.array(hit[name])
        d, ci = diff_ci(a) if name != names[0] else (0.0, [0.0, 0.0])
        res["strategies"][name] = {"answer_in_passage": float(a.mean()), "answer_diff_vs_baseline": d, "answer_diff_ci95": ci,
                                   "correct_paper_used": float(h.mean()), "answer_in_passage_hard_fields": float(a[hard].mean()), "answer_in_passage_other_fields": float(a[~hard].mean())}
        logger.info("%-46s answer %.3f (%+.3f)  paper %.3f  hard fields %.3f", name, a.mean(), d, h.mean(), a[hard].mean())
    logger.info("upper bound: answer in the candidate pool for %.3f of questions", np.mean(bound))
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    {"fetch": fetch, "eval": evaluate}[sys.argv[1] if len(sys.argv) > 1 else "eval"]()
