"""Ablation suite: layer-wise probing, parameter-matched fairness check, multi-seed rigor.

Answers three concrete questions the headline FFN-vs-KAN run can't:
  1. Layer-wise:      at which DistilBERT depth does hallucination signal become separable,
                       and does that differ between FFN and KAN heads?
  2. Width/grid-matched: does KAN's calibration edge survive once parameter count is controlled for?
  3. Multi-seed:      is the FFN-vs-KAN gap bigger than run-to-run noise?
"""
import json
import logging
import time
import webbrowser

import numpy as np
import torch

from config import EXPERIMENTS_DIR, CHECKPOINTS_DIR, RESULTS_DIR, Config, NUM_ENCODER_LAYERS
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


def _run_one(arch: str, X_train, y_train, X_val, y_val, X_test, y_test, seed, **model_kwargs):
    torch.manual_seed(seed)
    if arch == "ffn":
        model = StandardFFNHead(in_dim=X_train.shape[1], hidden=model_kwargs.get("hidden", 32))
    else:
        model = KANHead(
            in_dim=X_train.shape[1],
            hidden=model_kwargs.get("hidden", 32),
            grid_size=model_kwargs.get("grid_size", 5),
            spline_order=model_kwargs.get("spline_order", 3),
        )
    model, history = train_head(
        model, X_train, y_train, X_val, y_val,
        epochs=model_kwargs.get("epochs", 60), lr=model_kwargs.get("lr", 1e-3),
        weight_decay=model_kwargs.get("weight_decay", 1e-4), seed=seed,
    )
    probs = predict_proba(model, X_test)
    metrics = compute_metrics(y_test, probs)
    metrics["params"] = param_count(model)
    return model, metrics, history


def layerwise_ablation(splits, X_train_all, y_train, X_val_all, y_val, X_test_all, y_test, cfg: Config):
    logger.info("=== Layer-wise probing ablation (layers 0-%d) ===", NUM_ENCODER_LAYERS)
    results = []
    for layer in range(NUM_ENCODER_LAYERS + 1):
        Xtr = select_layer(X_train_all, layer)
        Xv = select_layer(X_val_all, layer)
        Xte = select_layer(X_test_all, layer)
        for arch in ["ffn", "kan"]:
            _, metrics, _ = _run_one(
                arch, Xtr, y_train, Xv, y_val, Xte, y_test, seed=cfg.seed,
                hidden=cfg.hidden_dim, grid_size=cfg.grid_size, spline_order=cfg.spline_order, epochs=cfg.epochs,
            )
            row = {"layer": layer, "arch": arch, **metrics}
            results.append(row)
            logger.info(
                "  layer=%d arch=%-3s f1=%.4f auroc=%.4f ece=%.4f params=%d",
                layer, arch, metrics["f1"], metrics["auroc"], metrics["ece"], metrics["params"],
            )
    return results


def width_grid_ablation(X_train, y_train, X_val, y_val, X_test, y_test, cfg: Config):
    logger.info("=== Parameter-matched (width/grid) ablation, at layer=%d ===", cfg.layer)
    results = []
    for hidden in [16, 32, 64, 128, 256]:
        _, metrics, _ = _run_one(
            "ffn", X_train, y_train, X_val, y_val, X_test, y_test, seed=cfg.seed,
            hidden=hidden, epochs=cfg.epochs,
        )
        row = {"config_type": "ffn_width", "config_value": hidden, "arch": "ffn", **metrics}
        results.append(row)
        logger.info("  FFN hidden=%-4d f1=%.4f auroc=%.4f ece=%.4f params=%d",
                     hidden, metrics["f1"], metrics["auroc"], metrics["ece"], metrics["params"])

    for grid_size in [2, 3, 5, 8]:
        _, metrics, _ = _run_one(
            "kan", X_train, y_train, X_val, y_val, X_test, y_test, seed=cfg.seed,
            hidden=cfg.hidden_dim, grid_size=grid_size, spline_order=cfg.spline_order, epochs=cfg.epochs,
        )
        row = {"config_type": "kan_grid", "config_value": grid_size, "arch": "kan", **metrics}
        results.append(row)
        logger.info("  KAN grid_size=%-4d f1=%.4f auroc=%.4f ece=%.4f params=%d",
                     grid_size, metrics["f1"], metrics["auroc"], metrics["ece"], metrics["params"])
    return results


def multiseed_ablation(X_train, y_train, X_val, y_val, X_test, y_test, cfg: Config, seeds=(0, 1, 2, 3, 4)):
    logger.info("=== Multi-seed rigor, %d seeds, at layer=%d ===", len(seeds), cfg.layer)
    results = []
    for seed in seeds:
        for arch in ["ffn", "kan"]:
            _, metrics, _ = _run_one(
                arch, X_train, y_train, X_val, y_val, X_test, y_test, seed=seed,
                hidden=cfg.hidden_dim, grid_size=cfg.grid_size, spline_order=cfg.spline_order, epochs=cfg.epochs,
            )
            row = {"seed": seed, "arch": arch, **metrics}
            results.append(row)
            logger.info(
                "  seed=%d arch=%-3s f1=%.4f auroc=%.4f ece=%.4f",
                seed, arch, metrics["f1"], metrics["auroc"], metrics["ece"],
            )
    return results


def summarize_multiseed(results):
    summary = {}
    for arch in ["ffn", "kan"]:
        rows = [r for r in results if r["arch"] == arch]
        summary[arch] = {}
        for key in ["accuracy", "f1", "auroc", "pr_auc", "ece", "brier"]:
            vals = np.array([r[key] for r in rows])
            summary[arch][key] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return summary


def main():
    cfg = Config()
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    CHECKPOINTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    logger.info("Building data splits (n_rows=%d, seed=%d)", cfg.n_rows, cfg.seed)
    splits = build_splits(n_rows=cfg.n_rows, seed=cfg.seed)

    logger.info("Encoding all layers (cached after first run)...")
    X_train_all, y_train = embed_split_all_layers("train", splits["train"], cfg)
    X_val_all, y_val = embed_split_all_layers("val", splits["val"], cfg)
    X_test_all, y_test = embed_split_all_layers("test", splits["test"], cfg)
    logger.info("Encoded. Elapsed %.1fs", time.time() - t0)

    # --- Ablation 1: layer-wise ---
    t1 = time.time()
    layerwise_results = layerwise_ablation(splits, X_train_all, y_train, X_val_all, y_val, X_test_all, y_test, cfg)
    with open(EXPERIMENTS_DIR / "layerwise.json", "w") as f:
        json.dump(layerwise_results, f, indent=2)
    logger.info("Layer-wise ablation done in %.1fs", time.time() - t1)

    # --- Ablation 2: width/grid matched, at the final layer ---
    t2 = time.time()
    Xtr_final = select_layer(X_train_all, cfg.layer)
    Xv_final = select_layer(X_val_all, cfg.layer)
    Xte_final = select_layer(X_test_all, cfg.layer)
    width_grid_results = width_grid_ablation(Xtr_final, y_train, Xv_final, y_val, Xte_final, y_test, cfg)
    with open(EXPERIMENTS_DIR / "width_grid.json", "w") as f:
        json.dump(width_grid_results, f, indent=2)
    logger.info("Width/grid ablation done in %.1fs", time.time() - t2)

    # --- Ablation 3: multi-seed rigor, at the final layer, default config ---
    t3 = time.time()
    multiseed_results = multiseed_ablation(Xtr_final, y_train, Xv_final, y_val, Xte_final, y_test, cfg)
    multiseed_summary = summarize_multiseed(multiseed_results)
    with open(EXPERIMENTS_DIR / "multiseed.json", "w") as f:
        json.dump({"raw": multiseed_results, "summary": multiseed_summary}, f, indent=2)
    logger.info("Multi-seed ablation done in %.1fs", time.time() - t3)

    # --- Headline run: canonical checkpoints (default seed, final layer) for the demo app + report ---
    t4 = time.time()
    ffn_model, ffn_metrics_raw, ffn_history = _run_one(
        "ffn", Xtr_final, y_train, Xv_final, y_val, Xte_final, y_test, seed=cfg.seed, hidden=cfg.hidden_dim, epochs=cfg.epochs,
    )
    kan_model, kan_metrics_raw, kan_history = _run_one(
        "kan", Xtr_final, y_train, Xv_final, y_val, Xte_final, y_test, seed=cfg.seed,
        hidden=cfg.hidden_dim, grid_size=cfg.grid_size, spline_order=cfg.spline_order, epochs=cfg.epochs,
    )
    ffn_params, kan_params = ffn_metrics_raw.pop("params"), kan_metrics_raw.pop("params")
    probs_ffn = predict_proba(ffn_model, Xte_final)
    probs_kan = predict_proba(kan_model, Xte_final)

    torch.save(ffn_model.state_dict(), CHECKPOINTS_DIR / "ffn_head.pt")
    torch.save(kan_model.state_dict(), CHECKPOINTS_DIR / "kan_head.pt")
    with open(CHECKPOINTS_DIR / "config.json", "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    logger.info("Headline run + checkpoints saved. Elapsed %.1fs", time.time() - t4)

    # --- Plots + full report ---
    t5 = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_metric_comparison(ffn_metrics_raw, kan_metrics_raw)
    plot_calibration(ffn_metrics_raw, kan_metrics_raw)
    plot_reliability_diagram(y_test, probs_ffn, probs_kan)
    plot_training_curves(ffn_history, kan_history)
    plot_kan_functions(kan_model)
    plot_layerwise(layerwise_results)
    plot_width_grid(width_grid_results)
    plot_multiseed(multiseed_summary)

    summary = {
        "n_rows_subsampled": cfg.n_rows,
        "train_size": int(Xtr_final.shape[0]),
        "val_size": int(Xv_final.shape[0]),
        "test_size": int(Xte_final.shape[0]),
        "ffn_params": ffn_params,
        "kan_params": kan_params,
        "metrics_ffn": ffn_metrics_raw,
        "metrics_kan": kan_metrics_raw,
        "elapsed_seconds": time.time() - t0,
    }
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    report_path = generate_report(RESULTS_DIR, summary, y_test, probs_ffn, probs_kan, experiments_dir=EXPERIMENTS_DIR)
    logger.info("Full report (with ablations) written to %s. Elapsed %.1fs", report_path, time.time() - t5)
    webbrowser.open(f"file://{report_path.resolve()}")

    logger.info("ALL EXPERIMENTS DONE in %.1fs total", time.time() - t0)
    return {
        "layerwise": layerwise_results,
        "width_grid": width_grid_results,
        "multiseed": multiseed_results,
        "multiseed_summary": multiseed_summary,
        "ffn_metrics": ffn_metrics_raw,
        "kan_metrics": kan_metrics_raw,
    }


if __name__ == "__main__":
    main()
