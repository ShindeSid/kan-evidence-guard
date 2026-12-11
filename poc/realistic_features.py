"""Turn (passage, question, answer) items into model inputs, and cache them.

Every item becomes:
  emb    frozen DistilBERT embedding of the answer (all 7 layers, so layer-wise probing stays possible)
  extra  four named features, each scaled to [-3, 3]:
           overlap          share of the answer's words found in the passage
           sentence_overlap same, against only the passage sentence that best matches the question
           entailment       best P(entail) over the passage's sentences (sentence-level NLI)
           contradiction    best P(contradict) over the passage's sentences
The cache lets the training, KAN-proof-of-concept and probing scripts reuse one feature pass.

Run:  python realistic_features.py        (builds features for data/realistic/examples.json)
"""
import json
import logging

import numpy as np

from config import DATA_DIR
from data import scaled_overlap_feature, scaled_sentence_overlap_feature
from encode import embed_answer_pooled_all_layers
from nli import nli_probs_sentence, scale_nli

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ENCODER = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH = 16
FEATURE_NAMES = ["overlap", "sentence_overlap", "entailment", "contradiction"]
OUT = DATA_DIR / "realistic"


def featurize_items(items: list) -> dict:
    """items: dicts with "passage", "question", "answer". Returns arrays emb (n,7,768) float16,
    extra (n,4) float32 (scaled), nli_raw (n,2) float32 (unscaled [entail, contradict])."""
    emb_parts = []
    for s in range(0, len(items), BATCH):
        chunk = items[s:s + BATCH]
        prefixes = [f"Context: {c['passage']}\nQuestion: {c['question']}\nAnswer: " for c in chunk]
        emb_parts.append(embed_answer_pooled_all_layers(prefixes, [c["answer"] for c in chunk], ENCODER,
                                                        max_length=MAX_LENGTH))
        if (s // BATCH) % 25 == 0:
            logger.info("embedded %d/%d", min(s + BATCH, len(items)), len(items))
    emb = np.concatenate(emb_parts).astype(np.float16)

    ov = np.array([[scaled_overlap_feature(c["passage"], c["answer"]),
                    scaled_sentence_overlap_feature(c["passage"], c["question"], c["answer"])] for c in items],
                  dtype=np.float32)
    logger.info("running sentence-level NLI on %d items...", len(items))
    raw = nli_probs_sentence([c["passage"] for c in items], [c["question"] for c in items],
                             [c["answer"] for c in items])
    extra = np.concatenate([ov, scale_nli(raw)], axis=1).astype(np.float32)
    return {"emb": emb, "extra": extra, "nli_raw": raw}


def load_realistic(layer: int = 6):
    """Returns (X, meta) for the realistic dataset: X is (n, 768 + 4) float32 using the given layer, meta is the
    list of example dicts in the same order, with the cached raw NLI scores added."""
    meta = json.loads((OUT / "examples.json").read_text(encoding="utf-8"))
    z = np.load(OUT / "features.npz")
    X = np.concatenate([z["emb"][:, layer].astype(np.float32), z["extra"]], axis=1)
    for m, (e, c) in zip(meta, z["nli_raw"]):
        m["nli_entail"], m["nli_contra"] = float(e), float(c)
    return X, meta


def main():
    examples = json.loads((OUT / "examples.json").read_text(encoding="utf-8"))
    logger.info("featurizing %d examples", len(examples))
    feats = featurize_items(examples)
    np.savez_compressed(OUT / "features.npz", **feats)
    logger.info("saved %s", OUT / "features.npz")


if __name__ == "__main__":
    main()
