"""Plots for the presentation: metric comparison, calibration, training curves, KAN function shapes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from metrics import reliability_bins

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def plot_metric_comparison(metrics_ffn: dict, metrics_kan: dict, save_name="metric_comparison.png"):
    keys = ["accuracy", "precision", "recall", "f1", "auroc", "pr_auc"]
    ffn_vals = [metrics_ffn[k] for k in keys]
    kan_vals = [metrics_kan[k] for k in keys]

    x = np.arange(len(keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, ffn_vals, width, label="Standard FFN head")
    ax.bar(x + width / 2, kan_vals, width, label="KAN head")
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Hallucination detection: standard FFN vs KAN head")
    ax.legend()
    for i, v in enumerate(ffn_vals):
        ax.text(i - width / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(kan_vals):
        ax.text(i + width / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_calibration(metrics_ffn, metrics_kan, save_name="calibration_bars.png"):
    labels = ["ECE", "Brier"]
    ffn_vals = [metrics_ffn["ece"], metrics_ffn["brier"]]
    kan_vals = [metrics_kan["ece"], metrics_kan["brier"]]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(x - width / 2, ffn_vals, width, label="Standard FFN head")
    ax.bar(x + width / 2, kan_vals, width, label="KAN head")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Calibration (lower is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_reliability_diagram(y_true, probs_ffn, probs_kan, save_name="reliability_diagram.png"):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")

    for probs, label in [(probs_ffn, "Standard FFN"), (probs_kan, "KAN")]:
        conf, acc, counts, _ = reliability_bins(y_true, probs, n_bins=10)
        mask = counts > 0
        ax.plot(conf[mask], acc[mask], marker="o", label=label)

    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency of hallucination")
    ax.set_title("Reliability diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_training_curves(history_ffn, history_kan, save_name="training_curves.png"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for hist, label, color in [(history_ffn, "FFN", "tab:blue"), (history_kan, "KAN", "tab:orange")]:
        epochs = [h["epoch"] for h in hist]
        ax.plot(epochs, [h["train_loss"] for h in hist], color=color, linestyle="-", label=f"{label} train")
        ax.plot(epochs, [h["val_loss"] for h in hist], color=color, linestyle="--", label=f"{label} val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title("Training curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_layerwise(layerwise_results: list, save_name="ablation_layerwise.png"):
    layers = sorted({r["layer"] for r in layerwise_results})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metric_keys = ["f1", "auroc", "ece"]
    titles = ["F1 (higher better)", "AUROC (higher better)", "ECE (lower better)"]
    for ax, key, title in zip(axes, metric_keys, titles):
        for arch, label, color in [("ffn", "Standard FFN", "tab:blue"), ("kan", "KAN", "tab:orange")]:
            vals = [next(r[key] for r in layerwise_results if r["layer"] == l and r["arch"] == arch) for l in layers]
            ax.plot(layers, vals, marker="o", label=label, color=color)
        ax.set_xlabel("DistilBERT hidden layer (0 = embeddings, 6 = final)")
        ax.set_title(title)
        ax.set_xticks(layers)
    axes[0].legend()
    fig.suptitle("Layer-wise probing: where does hallucination signal become separable?")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_width_grid(width_grid_results: list, save_name="ablation_width_grid.png"):
    ffn_rows = sorted([r for r in width_grid_results if r["config_type"] == "ffn_width"], key=lambda r: r["params"])
    kan_rows = sorted([r for r in width_grid_results if r["config_type"] == "kan_grid"], key=lambda r: r["params"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, title in zip(axes, ["ece", "f1"], ["Calibration (ECE) vs parameter count", "F1 vs parameter count"]):
        ax.plot([r["params"] for r in ffn_rows], [r[key] for r in ffn_rows], marker="o", label="FFN (widening hidden dim)", color="tab:blue")
        ax.plot([r["params"] for r in kan_rows], [r[key] for r in kan_rows], marker="s", label="KAN (growing grid size)", color="tab:orange")
        ax.set_xlabel("trainable parameters")
        ax.set_ylabel(key.upper())
        ax.set_xscale("log")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Does KAN's calibration edge survive controlling for parameter count?")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_multiseed(multiseed_summary: dict, save_name="ablation_multiseed.png"):
    metrics_keys = ["f1", "auroc", "ece", "brier"]
    x = np.arange(len(metrics_keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, arch, label, color in [(-width / 2, "ffn", "Standard FFN", "tab:blue"), (width / 2, "kan", "KAN", "tab:orange")]:
        means = [multiseed_summary[arch][k]["mean"] for k in metrics_keys]
        stds = [multiseed_summary[arch][k]["std"] for k in metrics_keys]
        ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in metrics_keys])
    ax.set_title("Multi-seed rigor: mean ± std across 5 random seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_kan_functions(kan_head, save_name="kan_learned_functions.png"):
    """Plot the learned phi(x) for the strongest edges feeding the KAN head's output neuron."""
    layer = kan_head.kan2  # hidden(32) -> output(1), most interpretable layer
    edge_ins = layer.top_edges(out_idx=0, k=6)
    x_vals = torch.linspace(-3, 3, 200)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for ax, in_idx in zip(axes.flat, edge_ins):
        y_vals = layer.edge_function(in_idx=in_idx, out_idx=0, x_vals=x_vals).numpy()
        ax.plot(x_vals.numpy(), y_vals)
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.set_title(f"hidden unit {in_idx} -> output")
    fig.suptitle("Learned KAN edge functions phi(x) (hidden layer -> hallucination logit)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.close(fig)
