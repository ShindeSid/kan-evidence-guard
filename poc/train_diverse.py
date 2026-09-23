"""Train FFN/KAN heads on the hand-curated, confound-free diverse dataset (diverse_data.py) and check
whether they generalize to real, natural full-sentence answers -- the same "does it actually
fact-check" validation as before, but on data built specifically to remove the shortcuts (raw length,
punctuation, single-generator voice) that made every previous attempt fail this exact check.

Facts are split by TOPIC (not by example) so no topic leaks between train/val/test, and the sanity
check runs on SANITY_FACTS -- topics that never appear anywhere in training at all.
"""
import json
import logging
import random
import time

import numpy as np
import torch

from config import CHECKPOINTS_DIR, Config
from data import Example, make_text_grounded, scaled_overlap_feature, scaled_sentence_overlap_feature
from diverse_data import FACTS, SANITY_FACTS, load_short_forms, wrap
from encode import embed_answer_pooled_all_layers, embed_split_answer_pooled, select_layer
from metrics import compute_metrics
from models import KANHead, StandardFFNHead, param_count
from train import predict_proba, train_head

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

GROUNDED_MAX_LENGTH = 160
N_AUGS_TRAIN = 6   # random wrapper re-draws per fact per class, to grow a 133-topic fact bank into
N_AUGS_EVAL = 3    # a usable number of training examples without touching the length/style balance
SHORT_FORM_PROB = 0.3  # fraction of augmentation slots that use a real short-phrase answer instead of
                        # a full sentence -- a live test found bare answers (e.g. "two") scored as
                        # confidently hallucinated even when correct, since training was 100% full
                        # sentences; mixing in real short forms (independent of label) closes that gap.

# A frozen, non-NLI-tuned DistilBERT's pooled embedding turned out NOT to linearly separate a true
# answer from a false one to the same question (measured cosine similarity ~0.93 either way) -- it
# encodes topic, not entailment. So the context here is built to literally restate the correct fact
# (like real HaluEval knowledge passages, which are extractive), and two explicit context-answer
# overlap features are concatenated to the embedding: overlap against the WHOLE context, and overlap
# against just the context SENTENCE that best matches the question (a crude retrieval step -- narrows
# the false-positive window from multi-fact passages where the wrong entity legitimately appears
# elsewhere for an unrelated reason, e.g. "born in Warsaw... later moved to Paris").
EXTRA_FEATURES = 2


def split_facts(seed: int):
    """Returns (idx, fact) pairs so short-form lookups (keyed by position in FACTS) survive the
    shuffle/split."""
    rng = random.Random(seed)
    indexed = list(enumerate(FACTS))
    rng.shuffle(indexed)
    n = len(indexed)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    return indexed[:n_train], indexed[n_train : n_train + n_val], indexed[n_train + n_val :]


def facts_to_examples(indexed_facts, n_augs: int, rng: random.Random, short_forms: dict) -> list:
    """Context is built to literally restate the correct fact (extractive, like real HaluEval knowledge
    passages) -- the SAME context is used for both the true and false answer to a given question, since
    real supporting knowledge doesn't change based on what the user answered."""
    examples = []
    for idx, (_topic, context, question, true_fact, false_fact) in indexed_facts:
        full_context = f"{context} {true_fact}"
        short_true = short_forms.get(f"{idx}_true")
        short_false = short_forms.get(f"{idx}_false")
        for _ in range(n_augs):
            t = short_true if (short_true and rng.random() < SHORT_FORM_PROB) else wrap(true_fact, rng)
            examples.append(Example(text=make_text_grounded(full_context, question, t), label=0, answer_text=t))
            f = short_false if (short_false and rng.random() < SHORT_FORM_PROB) else wrap(false_fact, rng)
            examples.append(Example(text=make_text_grounded(full_context, question, f), label=1, answer_text=f))
    rng.shuffle(examples)
    return examples


def _context_of(example) -> str:
    return example.text.split("\nQuestion:")[0].removeprefix("Context: ")


def _question_of(example) -> str:
    return example.text.split("\nQuestion:")[1].split("\nAnswer:")[0].strip()


def add_overlap_features(X: np.ndarray, examples: list) -> np.ndarray:
    """Concatenate both explicit overlap features as extra input columns."""
    feats = np.array(
        [
            [
                scaled_overlap_feature(_context_of(e), e.answer_text),
                scaled_sentence_overlap_feature(_context_of(e), _question_of(e), e.answer_text),
            ]
            for e in examples
        ],
        dtype=np.float32,
    )
    return np.concatenate([X, feats], axis=1)


def length_confound_precheck(train_ex, test_ex):
    """Fast (no-DistilBERT) sanity check: does raw word count alone still predict the label? Run
    before the slow encode+train cycle so a bad wrapper distribution fails fast."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    def feats(examples):
        X = np.array([[len(e.answer_text.split())] for e in examples], dtype=float)
        y = np.array([e.label for e in examples], dtype=float)
        return X, y

    right_lens = [len(e.answer_text.split()) for e in train_ex if e.label == 0]
    wrong_lens = [len(e.answer_text.split()) for e in train_ex if e.label == 1]
    logger.info(
        "  length check: truthful mean=%.2f median=%.0f | hallucinated mean=%.2f median=%.0f",
        np.mean(right_lens), np.median(right_lens), np.mean(wrong_lens), np.median(wrong_lens),
    )
    Xtr, ytr = feats(train_ex)
    Xte, yte = feats(test_ex)
    clf = LogisticRegression().fit(Xtr, ytr)
    auroc = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
    logger.info("  length-only baseline AUROC: %.4f (0.50 = no shortcut, >0.65 = danger)", auroc)
    return auroc


def _predict_one(ffn, kan, cfg, full_context: str, question: str, answer: str):
    prefix = f"Context: {full_context}\nQuestion: {question}\nAnswer: "
    X_all = embed_answer_pooled_all_layers([prefix], [answer], cfg.encoder_model, max_length=GROUNDED_MAX_LENGTH)
    emb = select_layer(X_all, cfg.layer)[0]
    ov = scaled_overlap_feature(full_context, answer)
    sov = scaled_sentence_overlap_feature(full_context, question, answer)
    x = torch.tensor(np.concatenate([emb, [ov, sov]]), dtype=torch.float32)
    with torch.no_grad():
        pf = torch.sigmoid(ffn(x.unsqueeze(0))).item()
        pk = torch.sigmoid(kan(x.unsqueeze(0))).item()
    return pf, pk


def run_sanity_check(ffn, kan, cfg, n_variants: int = 3, seed: int = 999):
    short_forms = load_short_forms()
    logger.info("=== Sanity check: %d never-trained-on topics, %d phrasing variants + short-form each ===",
                len(SANITY_FACTS), n_variants)
    rng = random.Random(seed)
    correct_ffn = correct_kan = total = 0

    def score(full_context, question, answer, is_true, label_tag):
        nonlocal correct_ffn, correct_kan, total
        pf, pk = _predict_one(ffn, kan, cfg, full_context, question, answer)
        pred_ffn_true, pred_kan_true = pf < 0.5, pk < 0.5
        correct_ffn += int(pred_ffn_true == is_true)
        correct_kan += int(pred_kan_true == is_true)
        total += 1
        logger.info("  [%s] %-70s FFN=%.3f (%s) KAN=%.3f (%s)", label_tag, answer, pf,
                    "ok" if pred_ffn_true == is_true else "WRONG", pk,
                    "ok" if pred_kan_true == is_true else "WRONG")

    for local_idx, (_topic, context, question, true_fact, false_fact) in enumerate(SANITY_FACTS):
        idx = local_idx + len(FACTS)
        full_context = f"{context} {true_fact}"
        for _ in range(n_variants):
            score(full_context, question, wrap(true_fact, rng), True, "TRUE ")
            score(full_context, question, wrap(false_fact, rng), False, "FALSE")
        short_true = short_forms.get(f"{idx}_true")
        short_false = short_forms.get(f"{idx}_false")
        if short_true:
            score(full_context, question, short_true, True, "TRUE-SHORT ")
        if short_false:
            score(full_context, question, short_false, False, "FALSE-SHORT")

    logger.info("Sanity check accuracy: FFN %d/%d, KAN %d/%d", correct_ffn, total, correct_kan, total)
    return correct_ffn / total, correct_kan / total


def main():
    cfg = Config()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    t0 = time.time()

    logger.info("Splitting %d hand-curated facts by topic (no topic crosses train/val/test)...", len(FACTS))
    train_facts, val_facts, test_facts = split_facts(cfg.seed)
    logger.info("  train: %d topics, val: %d topics, test: %d topics", len(train_facts), len(val_facts), len(test_facts))

    short_forms = load_short_forms()
    rng = random.Random(cfg.seed)
    train_ex = facts_to_examples(train_facts, N_AUGS_TRAIN, rng, short_forms)
    val_ex = facts_to_examples(val_facts, N_AUGS_EVAL, rng, short_forms)
    test_ex = facts_to_examples(test_facts, N_AUGS_EVAL, rng, short_forms)
    logger.info("  train: %d examples, val: %d examples, test: %d examples", len(train_ex), len(val_ex), len(test_ex))

    logger.info("Length-only confound precheck (fast, no encoder):")
    confound_auroc = length_confound_precheck(train_ex, test_ex)
    if confound_auroc > 0.70:
        logger.warning("Length-only baseline is suspiciously predictive (%.4f) -- wrapper randomization "
                        "may not be balanced. Continuing anyway, but treat results with suspicion.", confound_auroc)

    logger.info("Encoding (answer-span pooled, cached after first run)...")
    Xtr_all, ytr = embed_split_answer_pooled("train_diverse_ov", train_ex, cfg)
    Xv_all, yv = embed_split_answer_pooled("val_diverse_ov", val_ex, cfg)
    Xte_all, yte = embed_split_answer_pooled("test_diverse_ov", test_ex, cfg)
    Xtr = add_overlap_features(select_layer(Xtr_all, cfg.layer), train_ex)
    Xv = add_overlap_features(select_layer(Xv_all, cfg.layer), val_ex)
    Xte = add_overlap_features(select_layer(Xte_all, cfg.layer), test_ex)
    logger.info("Encoded. Elapsed %.1fs", time.time() - t0)

    in_dim = Xtr.shape[1]
    logger.info("Training FFN (in_dim=%d, extra_dim=%d)...", in_dim, EXTRA_FEATURES)
    ffn = StandardFFNHead(in_dim=in_dim, hidden=cfg.hidden_dim, extra_dim=EXTRA_FEATURES)
    ffn, ffn_history = train_head(ffn, Xtr, ytr, Xv, yv, epochs=cfg.epochs, seed=cfg.seed)
    logger.info("Training KAN (in_dim=%d, extra_dim=%d)...", in_dim, EXTRA_FEATURES)
    kan = KANHead(in_dim=in_dim, hidden=cfg.hidden_dim, grid_size=cfg.grid_size, spline_order=cfg.spline_order,
                  extra_dim=EXTRA_FEATURES)
    kan, kan_history = train_head(kan, Xtr, ytr, Xv, yv, epochs=cfg.epochs, seed=cfg.seed)

    pf = predict_proba(ffn, Xte)
    pk = predict_proba(kan, Xte)
    mf = compute_metrics(yte, pf)
    mk = compute_metrics(yte, pk)
    logger.info("Held-out diverse test set (unseen topics):")
    logger.info("  FFN: %s", {k: round(v, 4) for k, v in mf.items()})
    logger.info("  KAN: %s", {k: round(v, 4) for k, v in mk.items()})

    sanity_ffn_acc, sanity_kan_acc = run_sanity_check(ffn, kan, cfg)

    logger.info("=== SUMMARY ===")
    logger.info("Held-out AUROC (unseen topics): FFN=%.4f KAN=%.4f", mf["auroc"], mk["auroc"])
    logger.info("Sanity-check accuracy (fully disjoint topics, never trained on): FFN=%.2f KAN=%.2f",
                sanity_ffn_acc, sanity_kan_acc)

    if sanity_ffn_acc >= 0.7 and sanity_kan_acc >= 0.7:
        logger.info("GOOD ENOUGH -- saving as new demo checkpoints.")
        CHECKPOINTS_DIR.mkdir(exist_ok=True)
        torch.save(ffn.state_dict(), CHECKPOINTS_DIR / "ffn_head.pt")
        torch.save(kan.state_dict(), CHECKPOINTS_DIR / "kan_head.pt")
        cfg_dict = cfg.to_dict()
        cfg_dict["grounded"] = True
        cfg_dict["grounded_max_length"] = GROUNDED_MAX_LENGTH
        cfg_dict["in_dim"] = in_dim
        cfg_dict["use_overlap_feature"] = True
        cfg_dict["extra_dim"] = EXTRA_FEATURES
        with open(CHECKPOINTS_DIR / "config.json", "w") as f:
            json.dump(cfg_dict, f, indent=2)
        logger.info("Saved checkpoints/{ffn,kan}_head.pt and config.json (grounded=True, use_overlap_feature=True)")
    else:
        logger.warning("Sanity check accuracy below 0.7 -- NOT overwriting checkpoints. Needs another iteration.")

    logger.info("Total elapsed %.1fs", time.time() - t0)
    return mf, mk, sanity_ffn_acc, sanity_kan_acc


if __name__ == "__main__":
    main()
