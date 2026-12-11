"""Intrinsic hallucination awareness: does a language model's OWN internal state predict whether ITS OWN answer is wrong?

Every earlier experiment checked an answer written by someone else against evidence. This one tests the core research idea
directly, with no external evidence at all:

    question -> language model -> internal representation -+-> its own answer
                                                           +-> probability that this answer is wrong

A small open model (Qwen2.5-1.5B) answers real questions closed-book (few-shot, greedy). Each answer is checked against the gold answers,
which gives a label for the model's own hallucinations. Hidden states are recorded at three points:

    prompt      the last prompt token, before the model has produced anything ("does the model know that it does not know?")
    generated   the average over the states that produced the answer tokens
    end         the state after the answer is finished

Then a logistic-regression probe, an FFN head and a KAN head are trained on those states and compared, with the standard
output-confidence baselines (token probabilities) for scale. Splits and tests are paired, as in the other KAN experiments.

Run (GPU environment):  python intrinsic_probe.py generate      (about 15 to 20 minutes on an RTX 3050)
                        python intrinsic_probe.py probe         (repeated paired comparison)
Another model: INTRINSIC_MODEL=Qwen/Qwen2.5-0.5B python intrinsic_probe.py generate   (outputs are kept per model)
"""
import argparse
import json
import logging
import os
import re
import string
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from config import DATA_DIR, ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL = os.environ.get("INTRINSIC_MODEL", "Qwen/Qwen2.5-1.5B")
N_QUESTIONS = int(os.environ.get("INTRINSIC_N", 6000))
DEPTH_FRACTIONS = (0.3, 0.45, 0.6, 0.75, 0.9, 1.0)     # which layers to record, as fractions of the model's depth
POSITIONS = ["prompt", "generated", "end"]
MAX_NEW = 12
BATCH = 24
CHUNK = 480                                # questions per saved part
SEED = 17
SLUG = MODEL.split("/")[-1]
OUT = DATA_DIR / "intrinsic" / SLUG          # one folder per model
RESULTS = ROOT / "results" / "kan_poc"
_TIME_SENSITIVE = re.compile(r"\b(current|currently|now|latest|recent|recently|this year|today|new|newest|season \d+)\b", re.I)


def layers_for_model() -> list:
    """hidden_states indices to record (0 = embeddings, num_layers = the last layer)."""
    from transformers import AutoConfig
    n = AutoConfig.from_pretrained(MODEL).num_hidden_layers
    return sorted({max(1, round(n * f)) for f in DEPTH_FRACTIONS})


# ------------------------------------------------------------------ data and scoring
_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_NUMBER_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100"})


def normalize(text: str) -> str:
    """Lower case, no punctuation or articles, number words as digits ("eighteen" -> "18")."""
    text = text.lower().replace("-", " ")
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(_NUMBER_WORDS.get(w, w) for w in text.split())


def _contains(haystack: str, needle: str) -> bool:
    return bool(needle) and re.search(rf"(^| ){re.escape(needle)}( |$)", haystack) is not None


def is_correct(generated: str, golds) -> bool:
    """The answer matches a gold answer: either contains it, or is contained in it as whole words ("1967" for "1967 model year").
    Whole-word matching keeps "1" from matching "1967"; answers shorter than two characters are only accepted if they are digits."""
    g = normalize(generated)
    for gold in golds:
        n = normalize(gold)
        if _contains(g, n) or (len(g) >= 2 or g.isdigit()) and _contains(n, g):
            return True
    return False


def load_questions():
    df = pd.read_parquet(DATA_DIR / "nq_open" / "train-00000-of-00001.parquet")
    rng = np.random.default_rng(SEED)
    rows = []
    for i in rng.permutation(len(df)):
        q, golds = df["question"].iloc[i], [str(a) for a in df["answer"].iloc[i]]
        if 4 <= len(q.split()) <= 14 and golds and not _TIME_SENSITIVE.search(q):
            rows.append({"question": q[0].upper() + q[1:] + ("" if q.endswith("?") else "?"), "golds": golds})
        if len(rows) == N_QUESTIONS:
            break
    val = pd.read_parquet(DATA_DIR / "nq_open" / "validation-00000-of-00001.parquet")
    shots = []
    for i in range(len(val)):
        q, golds = val["question"].iloc[i], [str(a) for a in val["answer"].iloc[i]]
        if 4 <= len(q.split()) <= 10 and len(golds[0].split()) <= 3 and not _TIME_SENSITIVE.search(q):
            shots.append((q[0].upper() + q[1:] + "?", golds[0]))
        if len(shots) == 5:
            break
    return rows, shots


def build_prompt(question: str, shots) -> str:
    return "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in shots) + f"Question: {question}\nAnswer:"


# ------------------------------------------------------------------ generation
@torch.no_grad()
def generate():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    LAYERS = layers_for_model()
    (OUT / "layers.json").write_text(json.dumps(LAYERS))
    rows, shots = load_questions()
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:                      # Llama-family tokenizers ship without a padding token
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    logger.info("%s on %s: %d questions, %d-shot prompts, recording layers %s", MODEL, torch.cuda.get_device_name(0), len(rows), len(shots), LAYERS)
    for part, start in enumerate(range(0, len(rows), CHUNK)):
        path = OUT / f"part_{part:03d}.npz"
        if path.exists():
            continue
        chunk = rows[start:start + CHUNK]
        H, CONF, meta = [], [], []
        t0 = time.time()
        for b in range(0, len(chunk), BATCH):
            batch = chunk[b:b + BATCH]
            enc = tok([build_prompt(r["question"], shots) for r in batch], return_tensors="pt", padding=True).to("cuda")
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, output_hidden_states=True, output_scores=True,
                                 return_dict_in_generate=True, pad_token_id=pad)
            seqs = out.sequences[:, enc["input_ids"].shape[1]:]
            T = seqs.shape[1]
            # state that produced generation step s: the last position of that step's forward pass, at the chosen layers
            S = torch.stack([torch.stack([hs[L][:, -1, :] for L in LAYERS], dim=1) for hs in out.hidden_states], dim=1)  # (B, T, nl, d)
            logp = torch.stack([torch.log_softmax(sc.float(), dim=-1) for sc in out.scores], dim=1)                      # (B, T, V)
            chosen = logp.gather(-1, seqs.unsqueeze(-1)).squeeze(-1)                                                      # (B, T)
            entropy0 = -(logp[:, 0].exp() * logp[:, 0]).sum(-1)
            for i, r in enumerate(batch):
                n, cum = T, ""
                for j in range(T):
                    tid = int(seqs[i, j])
                    if tid in (eos, pad):
                        n = j
                        break
                    cum += tok.decode([tid])
                    if "\n" in cum:
                        n = j
                        break
                n = max(n, 1)
                answer = tok.decode(seqs[i, :n], skip_special_tokens=True).split("\n")[0].strip()
                H.append(torch.stack([S[i, 0], S[i, :n].mean(0), S[i, min(n, T - 1)]]).float().cpu().numpy().astype(np.float16))
                lp = chosen[i, :n]
                CONF.append([lp.mean().item(), lp.min().item(), lp[0].item(), entropy0[i].item(), float(n)])
                meta.append({"question": r["question"], "golds": r["golds"], "answer": answer, "correct": is_correct(answer, r["golds"])})
            del out, S, logp
            torch.cuda.empty_cache()
        np.savez_compressed(path, H=np.stack(H), conf=np.array(CONF, dtype=np.float32), wrong=np.array([not m["correct"] for m in meta]))
        (OUT / f"part_{part:03d}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        acc = np.mean([m["correct"] for m in meta])
        logger.info("part %d: %d questions in %.0fs, the model was correct on %.1f%%", part, len(chunk), time.time() - t0, 100 * acc)


# ------------------------------------------------------------------ probing
def load_all():
    parts = sorted(OUT.glob("part_*.npz"))
    zs = [np.load(p) for p in parts]
    metas = [json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in parts]
    return (np.concatenate([z["H"] for z in zs]), np.concatenate([z["conf"] for z in zs]), np.concatenate([z["wrong"] for z in zs]).astype(np.float32),
            [m for ms in metas for m in ms])


def split(n, seed):
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(0.6 * n), int(0.8 * n)
    return idx[:a], idx[a:b], idx[b:]


def _standardize(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return [(x - mu) / sd for x in (Xtr, *others)]


def linear_probe(Xtr, ytr, Xte):
    """The standard linear probe (logistic regression with an L2 penalty), trained on the GPU so that every setting can be swept."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, Xte = _standardize(Xtr, Xte)
    X, y = torch.tensor(Xtr, device=dev), torch.tensor(ytr, device=dev)
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    b = torch.zeros((), device=dev, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.02)
    for _ in range(250):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y) + 2e-3 * (w ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.sigmoid(torch.tensor(Xte, device=dev) @ w + b).cpu().numpy()


def head_predict(kind, Htr, ytr, Hva, yva, Hte, seed):
    from models import KANHead, StandardFFNHead
    from train import predict_proba, train_head
    d = Htr.shape[1]
    m = StandardFFNHead(in_dim=d, hidden=32) if kind == "FFN head" else KANHead(in_dim=d, hidden=32, grid_size=5, spline_order=3)
    m, _ = train_head(m, Htr, ytr, Hva, yva, epochs=30, lr=2e-3, batch_size=256, seed=seed)
    return predict_proba(m, Hte)


def paired(a, b):
    d = np.array(a) - np.array(b)
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    try:
        p = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        p = 1.0
    return {"mean_diff_auroc": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "wilcoxon_p": p}


def probe(repeats: int = 8, screen_repeats: int = 3):
    H, conf, y, meta = load_all()
    LAYERS = json.loads((OUT / "layers.json").read_text())
    n = len(y)
    logger.info("%d questions; the model was wrong on %.1f%% (those answers are the hallucinations)", n, 100 * y.mean())
    RESULTS.mkdir(parents=True, exist_ok=True)
    res = {"model": MODEL, "n_questions": int(n), "model_accuracy": float(1 - y.mean()), "layers": LAYERS, "positions": POSITIONS, "repeats": repeats}

    # confidence baselines: the first four need no training, the fifth is a small logistic regression
    names = ["mean token log-probability", "lowest token log-probability", "first token log-probability", "first token entropy"]
    scores = [-conf[:, 0], -conf[:, 1], -conf[:, 2], conf[:, 3]]
    res["confidence_baselines"] = {nm: float(roc_auc_score(y, s)) for nm, s in zip(names, scores)}
    aucs = []
    for r in range(repeats):
        tr, va, te = split(n, 100 + r)
        sc = StandardScaler().fit(conf[tr])
        aucs.append(roc_auc_score(y[te], LogisticRegression(max_iter=1000).fit(sc.transform(conf[tr]), y[tr]).predict_proba(sc.transform(conf[te]))[:, 1]))
    res["confidence_baselines"]["all five confidence numbers, logistic regression"] = float(np.mean(aucs))
    logger.info("confidence baselines: %s", {k: round(v, 3) for k, v in res["confidence_baselines"].items()})

    # stage 1: screen every (position, layer) with the fast linear probe
    screening = {}
    for pi, pos in enumerate(POSITIONS):
        for li, L in enumerate(LAYERS):
            X = H[:, pi, li].astype(np.float32)
            vals = []
            for r in range(screen_repeats):
                tr, va, te = split(n, 100 + r)
                vals.append(roc_auc_score(y[te], linear_probe(X[tr], y[tr], X[te])))
            screening[f"{pos}|{L}"] = float(np.mean(vals))
        logger.info("screening %-9s %s", pos, {L: round(screening[f"{pos}|{L}"], 3) for L in LAYERS})
    res["screening_linear_probe"] = screening
    selected = {pos: max(LAYERS, key=lambda L: screening[f"{pos}|{L}"]) for pos in POSITIONS}
    res["selected_layer_per_position"] = selected

    # stage 2: the paired comparison (linear probe, FFN head, KAN head) at the best layer of each position
    kinds = ["Logistic-regression probe", "FFN head", "KAN head"]
    table = {}
    for pi, pos in enumerate(POSITIONS):
        L = selected[pos]
        key = f"{pos}|{L}"
        X = H[:, pi, LAYERS.index(L)].astype(np.float32)
        table[key] = {k: [] for k in kinds}
        for r in range(repeats):
            tr, va, te = split(n, 100 + r)
            table[key]["Logistic-regression probe"].append(float(roc_auc_score(y[te], linear_probe(X[tr], y[tr], X[te]))))
            for k in ("FFN head", "KAN head"):
                table[key][k].append(float(roc_auc_score(y[te], head_predict(k, X[tr], y[tr], X[va], y[va], X[te], seed=r))))
        logger.info("%-14s LR %.3f  FFN %.3f  KAN %.3f", key, *(np.mean(table[key][k]) for k in kinds))
    res["table"] = {k: {kk: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for kk, v in d.items()} for k, d in table.items()}
    res["raw"] = table
    res["kan_vs_ffn"] = {key: paired(d["KAN head"], d["FFN head"]) for key, d in table.items()}
    res["kan_vs_probe"] = {key: paired(d["KAN head"], d["Logistic-regression probe"]) for key, d in table.items()}
    res["best_setting"] = max(table, key=lambda key: np.mean(table[key]["KAN head"]))
    (RESULTS / f"intrinsic_probe_{SLUG}.json").write_text(json.dumps(res, indent=2))
    for key, c in res["kan_vs_ffn"].items():
        logger.info("KAN minus FFN at %-13s %+.4f AUROC, 95%% CI [%+.4f, %+.4f], p=%.3f", key, c["mean_diff_auroc"], *c["ci95"], c["wilcoxon_p"])


def combined(repeats: int = 8):
    """Does the internal state add anything BEYOND the model's own output confidence?

    Compared on the same splits, at the best layer of each position:
      confidence only    logistic regression on the five confidence numbers
      hidden state only  the FFN and KAN heads from probe()
      both together      hidden state plus the five confidence numbers (kept outside the heads' LayerNorm, as the named features were before)
    """
    from models import KANHead, StandardFFNHead
    from train import predict_proba, train_head
    H, conf, y, meta = load_all()
    LAYERS = json.loads((OUT / "layers.json").read_text())
    path = RESULTS / f"intrinsic_probe_{SLUG}.json"
    res = json.loads(path.read_text())
    n = len(y)
    out = {}
    for pi, pos in enumerate(POSITIONS):
        L = res["selected_layer_per_position"][pos]
        X = H[:, pi, LAYERS.index(L)].astype(np.float32)
        rows = {"confidence only (logistic regression)": [], "both: linear probe": [], "both: FFN head": [], "both: KAN head": []}
        for r in range(repeats):
            tr, va, te = split(n, 100 + r)
            sc = StandardScaler().fit(conf[tr])
            C = sc.transform(conf).astype(np.float32)
            rows["confidence only (logistic regression)"].append(float(roc_auc_score(y[te], LogisticRegression(max_iter=1000).fit(C[tr], y[tr]).predict_proba(C[te])[:, 1])))
            Z = np.concatenate([X, C], axis=1)
            rows["both: linear probe"].append(float(roc_auc_score(y[te], linear_probe(Z[tr], y[tr], Z[te]))))
            for kind, make in (("both: FFN head", lambda d: StandardFFNHead(in_dim=d, hidden=32, extra_dim=C.shape[1])),
                               ("both: KAN head", lambda d: KANHead(in_dim=d, hidden=32, grid_size=5, spline_order=3, extra_dim=C.shape[1]))):
                m, _ = train_head(make(Z.shape[1]), Z[tr], y[tr], Z[va], y[va], epochs=30, lr=2e-3, batch_size=256, seed=r)
                rows[kind].append(float(roc_auc_score(y[te], predict_proba(m, Z[te]))))
        key = f"{pos}|{L}"
        hidden_only = res["raw"][key]
        out[key] = {"means": {k: float(np.mean(v)) for k, v in rows.items()}, "raw": rows,
                    "hidden_only_means": {k: float(np.mean(v)) for k, v in hidden_only.items()},
                    "both_KAN_minus_confidence_only": paired(rows["both: KAN head"], rows["confidence only (logistic regression)"]),
                    "both_FFN_minus_confidence_only": paired(rows["both: FFN head"], rows["confidence only (logistic regression)"]),
                    "both_KAN_minus_both_FFN": paired(rows["both: KAN head"], rows["both: FFN head"])}
        logger.info("%-12s confidence %.3f | hidden FFN %.3f KAN %.3f | both: probe %.3f FFN %.3f KAN %.3f", key, out[key]["means"]["confidence only (logistic regression)"],
                    hidden_only["FFN head"] and np.mean(hidden_only["FFN head"]), np.mean(hidden_only["KAN head"]), out[key]["means"]["both: linear probe"],
                    out[key]["means"]["both: FFN head"], out[key]["means"]["both: KAN head"])
    res["combined"] = out
    path.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["generate", "probe", "combined"])
    ap.add_argument("--repeats", type=int, default=8)
    a = ap.parse_args()
    {"generate": lambda: generate(), "probe": lambda: probe(a.repeats), "combined": lambda: combined(a.repeats)}[a.action]()
