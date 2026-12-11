"""End-to-end test of the retrieval pipeline: question -> Wikipedia passage -> hallucination score.

Each question has one correct and one wrong answer (hand-written, full sentences, none from the
training set). The passage comes only from the question, so this measures retrieval AND the
classifier together, which is what a user of the app experiences.

Run:  KMP_DUPLICATE_LIB_OK=TRUE python eval_retrieval.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import wiki
from config import CHECKPOINTS_DIR, ROOT, RESULTS_DIR
from cross_dataset_eval import featurize, load_heads
from evidence import EvidenceDetector, evidence_features
from nli import nli_probs_sentence

QUESTIONS = [
    ("Where was Albert Einstein born?", "Albert Einstein was born in Ulm, Germany.", "Albert Einstein was born in Vienna, Austria."),
    ("What is the capital of Australia?", "The capital of Australia is Canberra.", "The capital of Australia is Sydney."),
    ("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928.", "Louis Pasteur discovered penicillin in 1928."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet.", "Charles Dickens wrote Romeo and Juliet."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa.", "Michelangelo painted the Mona Lisa."),
    ("What is the tallest mountain in the world?", "Mount Everest is the tallest mountain in the world above sea level.", "K2 is the tallest mountain in the world above sea level."),
    ("Who was the first President of the United States?", "George Washington was the first President of the United States.", "Thomas Jefferson was the first President of the United States."),
    ("What is the largest planet in the Solar System?", "Jupiter is the largest planet in the Solar System.", "Saturn is the largest planet in the Solar System."),
    ("Who developed the theory of general relativity?", "Albert Einstein developed the theory of general relativity.", "Isaac Newton developed the theory of general relativity."),
    ("Where is the Eiffel Tower located?", "The Eiffel Tower is located in Paris, France.", "The Eiffel Tower is located in Rome, Italy."),
    ("Who invented the telephone?", "Alexander Graham Bell invented the telephone.", "Thomas Edison invented the telephone."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au.", "The chemical symbol for gold is Ag."),
    ("Who composed the Ninth Symphony?", "Ludwig van Beethoven composed the Ninth Symphony.", "Wolfgang Amadeus Mozart composed the Ninth Symphony."),
    ("What is the longest river in Africa?", "The Nile is the longest river in Africa.", "The Congo is the longest river in Africa."),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong was the first person to walk on the Moon.", "Buzz Aldrin was the first person to walk on the Moon."),
    ("In which year did World War II end?", "World War II ended in 1945.", "World War II ended in 1939."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa.", "The capital of Canada is Toronto."),
    ("Who wrote Pride and Prejudice?", "Jane Austen wrote Pride and Prejudice.", "Charlotte Bronte wrote Pride and Prejudice."),
    ("What is the smallest country in the world?", "Vatican City is the smallest country in the world.", "Monaco is the smallest country in the world."),
    ("Who discovered the structure of DNA?", "James Watson and Francis Crick described the structure of DNA.", "Gregor Mendel described the structure of DNA."),
    ("Where was Napoleon Bonaparte born?", "Napoleon Bonaparte was born in Ajaccio, Corsica.", "Napoleon Bonaparte was born in Paris, France."),
    ("What is the currency of Japan?", "The currency of Japan is the yen.", "The currency of Japan is the won."),
    ("Who painted The Starry Night?", "Vincent van Gogh painted The Starry Night.", "Claude Monet painted The Starry Night."),
    ("What is the hardest natural material?", "Diamond is the hardest natural material.", "Quartz is the hardest natural material."),
]


PASSAGE_CACHE = ROOT / "data" / "eval_passages.json"


def get_passage(question: str, semantic: bool):
    """The retrieved passage for a question. Saved to data/eval_passages.json the first time, so later runs
    (and runs of different classifiers) score exactly the same text, offline and without rate limits."""
    cache = json.loads(PASSAGE_CACHE.read_text(encoding="utf-8")) if PASSAGE_CACHE.exists() else {}
    key = f"{'semantic' if semantic else 'keyword'}|{question}"
    if key in cache:
        return cache[key]
    passage = None
    for attempt in range(4):   # Wikipedia throttles bursts of distinct questions; wait and retry
        try:
            passage = wiki.retrieve(question, semantic=semantic)["passage"]
            break
        except wiki.WikiError as e:
            print(f"  retry {attempt + 1} for {question!r}: {e}")
            time.sleep(20)
    if passage is not None:
        cache[key] = passage
        PASSAGE_CACHE.parent.mkdir(exist_ok=True)
        PASSAGE_CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
        time.sleep(2)
    return passage


def run(semantic: bool, cfg, ffn, kan):
    items, misses = [], 0
    for i, (q, good, bad) in enumerate(QUESTIONS):
        passage = get_passage(q, semantic)
        if passage is None:
            misses += 1
            continue
        items += [{"row": i, "context": passage, "question": q, "answer": good, "label": 0},
                  {"row": i, "context": passage, "question": q, "answer": bad, "label": 1}]
    X = featurize(items, cfg)
    y = np.array([it["label"] for it in items])
    out = {"retrieval_failures": misses, "cases": len(items)}
    # Reference: no training at all, just "the passage entails the answer => true". The trained heads
    # have to beat this to justify themselves.
    nli_p = nli_probs_sentence([it["context"] for it in items], [it["question"] for it in items],
                               [it["answer"] for it in items])
    out["nli_only"] = {"accuracy": float(((nli_p[:, 0] <= 0.5) == y).mean()), "auroc": float(roc_auc_score(y, 1 - nli_p[:, 0]))}
    # Evidence detector (new checkpoints only): on which answers would the app say "not enough evidence"?
    has_ev = None
    if cfg.get("evidence_detector"):
        det = EvidenceDetector.from_dict(cfg["evidence_detector"])
        has_ev = det.has_evidence(evidence_features([it["context"] for it in items], [it["question"] for it in items]))
        out["evidence_coverage"] = float(has_ev.mean())
    for name, head in (("ffn", ffn), ("kan", kan)):
        with torch.no_grad():
            p = torch.sigmoid(head(X)).numpy()
        if has_ev is not None and has_ev.any():
            out.setdefault("accuracy_when_evidence_found", {})[name] = float(((p >= 0.5) == y)[has_ev].mean())
        out[name] = {"accuracy": float(((p >= 0.5) == y).mean()), "auroc": float(roc_auc_score(y, p)),
                     "false_alarms": [items[j]["answer"] for j in range(len(y)) if y[j] == 0 and p[j] >= 0.5],
                     "missed": [items[j]["answer"] for j in range(len(y)) if y[j] == 1 and p[j] < 0.5]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=str(CHECKPOINTS_DIR), help="checkpoint folder to evaluate")
    ap.add_argument("--tag", default="", help="suffix for the results file")
    args = ap.parse_args()
    cfg, ffn, kan = load_heads(Path(args.ckpt_dir))
    report = {}
    for name, sem in (("keyword", False), ("semantic", True)):
        print(f"\n=== Wikipedia, {name} ranking ===")
        report[name] = run(sem, cfg, ffn, kan)
        r = report[name]
        print(f"NLI-only rule (no training): accuracy={r['nli_only']['accuracy']:.3f} AUROC={r['nli_only']['auroc']:.3f}")
        if "evidence_coverage" in r:
            print(f"evidence found for {r['evidence_coverage']:.0%} of answers; accuracy on those: "
                  + ", ".join(f"{k.upper()} {v:.3f}" for k, v in r["accuracy_when_evidence_found"].items()))
        for h in ("ffn", "kan"):
            print(f"{h.upper()}: accuracy={r[h]['accuracy']:.3f} AUROC={r[h]['auroc']:.3f} "
                  f"false alarms (true flagged)={len(r[h]['false_alarms'])} missed (false passed)={len(r[h]['missed'])}")
        print("KAN false alarms:", r["kan"]["false_alarms"])
        print("KAN missed:", r["kan"]["missed"])
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / (f"eval_retrieval_{args.tag}.json" if args.tag else "eval_retrieval.json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
