"""Visualize probe accuracy and cross-lingual alignment across layers."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
from typing import Dict


def plot_accuracy_by_layer(
    acc_by_lang: Dict[str, np.ndarray],
    title: str = "Probe Accuracy by Layer",
    save_path: str = None
):
    """Line plot of probe accuracy per layer, one line per language."""
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = {"en": "#e63946", "hi": "#f4a261",
              "de": "#2a9d8f", "fr": "#457b9d", "zh": "#9b5de5"}

    for lang, accs in acc_by_lang.items():
        ax.plot(range(len(accs)), accs,
                label=lang.upper(), color=colors.get(lang, "gray"),
                linewidth=2, marker="o", markersize=4)

    ax.set_xlabel("Layer (0 = embedding)", fontsize=12)
    ax.set_ylabel("POS Probe Accuracy", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11)
    ax.set_xticks(range(len(list(acc_by_lang.values())[0])))
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved → {save_path}")
    plt.close()


def plot_alignment_by_layer(
    alignment: np.ndarray,
    title: str = "Cross-lingual Alignment (CKA) by Layer",
    save_path: str = None
):
    """Bar chart of CKA alignment scores per layer."""
    fig, ax = plt.subplots(figsize=(12, 4))
    peak = int(np.argmax(alignment))
    colors = ["#e63946" if i == peak else "#457b9d" for i in range(len(alignment))]
    ax.bar(range(len(alignment)), alignment, color=colors, edgecolor="white")
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Avg CKA (En vs others)", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_xticks(range(len(alignment)))
    ax.annotate(f"Peak: L{peak}  CKA={alignment[peak]:.3f}",
                xy=(peak, alignment[peak]),
                xytext=(peak + 0.3, alignment[peak] + 0.02),
                fontsize=9, color="#e63946")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved → {save_path}")
    plt.close()


def print_summary(acc_by_lang: Dict[str, np.ndarray], alignment: np.ndarray):
    print("\n── Probe Accuracy Summary ───────────────────────────────")
    for lang, accs in acc_by_lang.items():
        peak_layer = int(np.argmax(accs))
        print(f"  {lang.upper()}:  peak accuracy {accs[peak_layer]:.3f} at layer {peak_layer}")

    print(f"\n── Cross-lingual Alignment (CKA) ────────────────────────")
    peak = int(np.argmax(alignment))
    print(f"  Peak alignment: {alignment[peak]:.3f} at layer {peak}")
    print(f"  Mean alignment: {alignment.mean():.3f}")
