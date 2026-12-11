"""Train FFN/KAN heads with two extra entailment (NLI) features alongside the two word-overlap features.

Same data, splits, and sanity set as train_diverse.py, so numbers are directly comparable. The only
change is extra_dim 2 -> 4: [overlap, sentence_overlap, P(entailment), P(contradiction)].
--mode picks how NLI is aggregated: "passage" (whole context as one premise) or "sentence" (each sentence
its own premise, best entailment / worst contradiction). Checkpoints go to checkpoints_nli_<mode>/ and
the live classifier is untouched, unless --promote is given AND both heads reach 70% on the unseen-topic
sanity set.

Run:  KMP_DUPLICATE_LIB_OK=TRUE python train_nli.py [--mode passage|sentence] [--promote]
"""
import argparse
import json
import logging
import random
import time

import numpy as np
import torch

from config import CHECKPOINTS_DIR, ROOT, Config
from diverse_data import FACTS, SANITY_FACTS, load_short_forms, wrap
from encode import embed_answer_pooled_all_layers, embed_split_answer_pooled, select_layer
from metrics import compute_metrics
from models import KANHead, StandardFFNHead
from nli import MODES, nli_features
from train import predict_proba, train_head
from train_diverse import (GROUNDED_MAX_LENGTH, N_AUGS_EVAL, N_AUGS_TRAIN, _context_of, _question_of,
                           add_overlap_features, facts_to_examples, split_facts)
from data import scaled_overlap_feature, scaled_sentence_overlap_feature

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXTRA_FEATURES = 4


def add_nli_features(X: np.ndarray, examples: list, mode: str) -> np.ndarray:
    f = nli_features([_context_of(e) for e in examples], [_question_of(e) for e in examples],
                     [e.answer_text for e in examples], mode)
    return np.concatenate([X, f], axis=1)


def sanity_cases(n_variants: int = 3, seed: int = 999):
    """Same cases and RNG as train_diverse.run_sanity_check: (context, question, answer, is_true)."""
    short_forms = load_short_forms()
    rng = random.Random(seed)
    cases = []
    for local_idx, (_t, context, question, true_fact, false_fact) in enumerate(SANITY_FACTS):
        idx = local_idx + len(FACTS)
        full = f"{context} {true_fact}"
        for _ in range(n_variants):
            cases.append((full, question, wrap(true_fact, rng), True))
            cases.append((full, question, wrap(false_fact, rng), False))
        if short_forms.get(f"{idx}_true"):
            cases.append((full, question, short_forms[f"{idx}_true"], True))
        if short_forms.get(f"{idx}_false"):
            cases.append((full, question, short_forms[f"{idx}_false"], False))
    return cases


def featurize_cases(cases, cfg, mode):
    prefixes = [f"Context: {c}\nQuestion: {q}\nAnswer: " for c, q, _a, _t in cases]
    answers = [a for _c, _q, a, _t in cases]
    emb = select_layer(embed_answer_pooled_all_layers(prefixes, answers, cfg.encoder_model,
                                                      max_length=GROUNDED_MAX_LENGTH), cfg.layer)
    ov = np.array([[scaled_overlap_feature(c, a), scaled_sentence_overlap_feature(c, q, a)]
                   for c, q, a, _t in cases], dtype=np.float32)
    nli = nli_features([c for c, *_ in cases], [q for _c, q, *_ in cases], answers, mode)
    return torch.tensor(np.concatenate([emb, ov, nli], axis=1), dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="passage")
    ap.add_argument("--promote", action="store_true", help="replace the live checkpoints/ if the sanity gate passes")
    args = ap.parse_args()
    mode = args.mode
    cfg = Config()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    t0 = time.time()

    train_facts, val_facts, test_facts = split_facts(cfg.seed)
    short_forms = load_short_forms()
    rng = random.Random(cfg.seed)
    train_ex = facts_to_examples(train_facts, N_AUGS_TRAIN, rng, short_forms)
    val_ex = facts_to_examples(val_facts, N_AUGS_EVAL, rng, short_forms)
    test_ex = facts_to_examples(test_facts, N_AUGS_EVAL, rng, short_forms)

    Xtr_all, ytr = embed_split_answer_pooled("train_diverse_ov", train_ex, cfg)
    Xv_all, yv = embed_split_answer_pooled("val_diverse_ov", val_ex, cfg)
    Xte_all, yte = embed_split_answer_pooled("test_diverse_ov", test_ex, cfg)
    logger.info("Computing NLI features for %d examples...", len(train_ex) + len(val_ex) + len(test_ex))
    Xtr = add_nli_features(add_overlap_features(select_layer(Xtr_all, cfg.layer), train_ex), train_ex, mode)
    Xv = add_nli_features(add_overlap_features(select_layer(Xv_all, cfg.layer), val_ex), val_ex, mode)
    Xte = add_nli_features(add_overlap_features(select_layer(Xte_all, cfg.layer), test_ex), test_ex, mode)
    in_dim = Xtr.shape[1]
    logger.info("Features ready (in_dim=%d). Elapsed %.1fs", in_dim, time.time() - t0)

    ffn = StandardFFNHead(in_dim=in_dim, hidden=cfg.hidden_dim, extra_dim=EXTRA_FEATURES)
    ffn, _ = train_head(ffn, Xtr, ytr, Xv, yv, epochs=cfg.epochs, seed=cfg.seed)
    kan = KANHead(in_dim=in_dim, hidden=cfg.hidden_dim, grid_size=cfg.grid_size, spline_order=cfg.spline_order,
                  extra_dim=EXTRA_FEATURES)
    kan, _ = train_head(kan, Xtr, ytr, Xv, yv, epochs=cfg.epochs, seed=cfg.seed)

    mf = compute_metrics(yte, predict_proba(ffn, Xte))
    mk = compute_metrics(yte, predict_proba(kan, Xte))
    logger.info("Held-out (unseen topics) FFN: %s", {k: round(v, 4) for k, v in mf.items()})
    logger.info("Held-out (unseen topics) KAN: %s", {k: round(v, 4) for k, v in mk.items()})

    cases = sanity_cases()
    Xs = featurize_cases(cases, cfg, mode)
    truth = np.array([t for *_, t in cases])
    accs = {}
    for name, head in (("ffn", ffn), ("kan", kan)):
        with torch.no_grad():
            p = torch.sigmoid(head(Xs)).numpy()
        accs[name] = float(((p < 0.5) == truth).mean())
    logger.info("Sanity (%d cases, 12 unseen topics): FFN=%.3f KAN=%.3f", len(cases), accs["ffn"], accs["kan"])

    out_dir = ROOT / f"checkpoints_nli_{mode}"
    if args.promote and min(accs.values()) >= 0.7:   # same validation gate as train_diverse.py
        out_dir = CHECKPOINTS_DIR
    out_dir.mkdir(exist_ok=True)
    torch.save(ffn.state_dict(), out_dir / "ffn_head.pt")
    torch.save(kan.state_dict(), out_dir / "kan_head.pt")
    cfg_dict = cfg.to_dict()
    cfg_dict.update(grounded=True, grounded_max_length=GROUNDED_MAX_LENGTH, in_dim=in_dim,
                    use_overlap_feature=True, extra_dim=EXTRA_FEATURES, use_nli=True, nli_mode=mode)
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    logger.info("Saved to %s. Total %.1fs", out_dir, time.time() - t0)


if __name__ == "__main__":
    main()
