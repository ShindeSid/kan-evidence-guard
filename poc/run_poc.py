"""Build/regenerate the presentation report.

Always (re)trains the headline FFN/KAN comparison -- cheap (~1 min) since DistilBERT embeddings are
cached -- so training curves and predictions are always fresh and self-consistent. If
checkpoints/config.json exists (from experiments.py), reuses that config so the headline run matches
the ablation results. If experiments/*.json ablation results exist, folds them into the report too.

Usage:
    python run_poc.py
"""
import json
import logging
import random
import time
import webbrowser
from dataclasses import fields

import numpy as np
import torch

from config import CHECKPOINTS_DIR, EXPERIMENTS_DIR, RESULTS_DIR, Config
from data import build_splits
from encode import embed_split_all_layers, select_layer
from metrics import compute_metrics
from models import KANHead, StandardFFNHead, param_count
from report import generate_report
from train import predict_proba, train_head
from visualize import (
    plot_calibration,
    plot_kan_functions,
    plot_layerwise,
    plot_metric_comparison,
    plot_multiseed,
    plot_reliability_diagram,
    plot_training_curves,
    plot_width_grid,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config() -> Config:
    """checkpoints/config.json is shared with the grounded classifier (train_diverse.py), which adds
    extra keys (grounded, in_dim, extra_dim, ...) that aren't Config fields -- filter to the ones
    Config actually accepts so this doesn't crash when that file was written by train_diverse.py."""
    cfg_path = CHECKPOINTS_DIR / "config.json"
    if cfg_path.exists():
        logger.info("Using config.json from checkpoints/ (matches the ablation suite, if run).")
        raw = json.loads(cfg_path.read_text())
        valid_fields = {f.name for f in fields(Config)}
        return Config(**{k: v for k, v in raw.items() if k in valid_fields})
    logger.info("No checkpoints/config.json found -- using Config() defaults.")
    return Config()


def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    cfg = load_config()
    set_seed(cfg.seed)

    splits = build_splits(n_rows=cfg.n_rows, seed=cfg.seed)
    X_train_all, y_train = embed_split_all_layers("train", splits["train"], cfg)
    X_val_all, y_val = embed_split_all_layers("val", splits["val"], cfg)
    X_test_all, y_test = embed_split_all_layers("test", splits["test"], cfg)
    Xtr = select_layer(X_train_all, cfg.layer)
    Xv = select_layer(X_val_all, cfg.layer)
    Xte = select_layer(X_test_all, cfg.layer)

    ffn_model = StandardFFNHead(hidden=cfg.hidden_dim)
    ffn_model, ffn_history = train_head(ffn_model, Xtr, y_train, Xv, y_val, epochs=cfg.epochs, seed=cfg.seed)
    kan_model = KANHead(hidden=cfg.hidden_dim, grid_size=cfg.grid_size, spline_order=cfg.spline_order)
    kan_model, kan_history = train_head(kan_model, Xtr, y_train, Xv, y_val, epochs=cfg.epochs, seed=cfg.seed)

    probs_ffn = predict_proba(ffn_model, Xte)
    probs_kan = predict_proba(kan_model, Xte)
    metrics_ffn = compute_metrics(y_test, probs_ffn)
    metrics_kan = compute_metrics(y_test, probs_kan)

    logger.info("metric        FFN        KAN")
    for k in metrics_ffn:
        logger.info("%-12s %.4f     %.4f", k, metrics_ffn[k], metrics_kan[k])

    summary = {
        "n_rows_subsampled": cfg.n_rows,
        "train_size": int(Xtr.shape[0]), "val_size": int(Xv.shape[0]), "test_size": int(Xte.shape[0]),
        "ffn_params": param_count(ffn_model), "kan_params": param_count(kan_model),
        "metrics_ffn": metrics_ffn, "metrics_kan": metrics_kan,
        "elapsed_seconds": time.time() - t0,
    }
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_metric_comparison(metrics_ffn, metrics_kan)
    plot_calibration(metrics_ffn, metrics_kan)
    plot_reliability_diagram(y_test, probs_ffn, probs_kan)
    plot_training_curves(ffn_history, kan_history)
    plot_kan_functions(kan_model)

    layerwise_path = EXPERIMENTS_DIR / "layerwise.json"
    width_grid_path = EXPERIMENTS_DIR / "width_grid.json"
    multiseed_path = EXPERIMENTS_DIR / "multiseed.json"
    has_ablations = layerwise_path.exists()
    if has_ablations:
        logger.info("Found experiments/ ablation results -- including them in the report.")
        plot_layerwise(json.loads(layerwise_path.read_text()))
        plot_width_grid(json.loads(width_grid_path.read_text()))
        plot_multiseed(json.loads(multiseed_path.read_text())["summary"])

    report_path = generate_report(
        RESULTS_DIR, summary, y_test, probs_ffn, probs_kan,
        experiments_dir=EXPERIMENTS_DIR if has_ablations else None,
    )
    logger.info("Report: %s", report_path)
    webbrowser.open(f"file://{report_path.resolve()}")

    logger.info("Done in %.1fs. Results saved to %s", time.time() - t0, RESULTS_DIR)


if __name__ == "__main__":
    main()
